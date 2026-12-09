"""Prepare the full test split, verify device output, and retain every batch time."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import sleep
from zlib import crc32

MODEL_DIR = Path(__file__).resolve().parent / "model"
IMAGES = 10_000
PIXELS = 784
BATCH = 128
CLASSES = 10
REPEATS = 3


def prepare(archive, output):
    import numpy as np

    model = json.loads((MODEL_DIR / "nn_reference.json").read_text())
    assert sha256(archive.read_bytes()).hexdigest() == model["archive_sha256"]
    with np.load(archive, allow_pickle=False) as dataset:
        x = dataset["x_test"].reshape(IMAGES, PIXELS)
        truth = dataset["y_test"]
    assert x.dtype == truth.dtype == np.uint8
    assert truth[:128].tolist() == model["test_labels"]

    header = (MODEL_DIR / "nn_model.h").read_text()

    def integer_array(name, shape):
        values = re.search(rf"{name}\[\d+\] = \{{(.*?)\}};", header, re.S)[1]
        return np.array([int(value) for value in values.split(",") if value.strip()], dtype=np.int32).reshape(shape)

    weights1 = integer_array("nn_weight1", (64, PIXELS))
    weights2 = integer_array("nn_weight2", (CLASSES, 64))
    bias1 = integer_array("nn_bias1", (64,))
    bias2 = integer_array("nn_bias2", (CLASSES,))
    shift = int(re.search(r"#define NN_HIDDEN_SHIFT (\d+)", header)[1])
    hidden_acc = (x >> 1).astype(np.int32) @ weights1.T + bias1
    hidden = np.clip((np.maximum(hidden_acc, 0) + (1 << (shift - 1))) >> shift, 0, 127)
    scores = (hidden @ weights2.T + bias2).astype("<i4", copy=False)
    predictions = scores.argmax(axis=1).astype(np.uint8)
    assert scores[:128].tolist() == model["logits"]
    assert predictions[:128].tolist() == model["predictions"]
    correct = int(np.count_nonzero(predictions == truth))
    assert correct == model["host_full_test"]["int8_correct"]

    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("images.u8", x), ("truth.u8", truth), ("predictions.u8", predictions), ("scores.i32le", scores)):
        (output / name).write_bytes(values.tobytes())
    print(f"Host reference {correct}/{IMAGES} correct, input SHA-256 {sha256(x.tobytes()).hexdigest()}", flush=True)


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        block = stream.read(count - len(data))
        if not block:
            raise EOFError(f"Benchmark stopped after {len(data)}/{count} payload bytes")
        data.extend(block)
    return data


def collect(stream, serial_device, assets, output):
    image_data = (assets / "images.u8").read_bytes()
    truth = (assets / "truth.u8").read_bytes()
    predictions = (assets / "predictions.u8").read_bytes()
    scores = (assets / "scores.i32le").read_bytes()
    assert len(image_data) == IMAGES * PIXELS and len(truth) == len(predictions) == IMAGES
    assert len(scores) == IMAGES * CLASSES * 4

    environment = {}
    if serial_device:
        sleep(0.35)
        stream.reset_input_buffer()
        stream.write(b"b")
        stream.flush()

    line = stream.readline().decode("ascii").strip()
    while line.startswith("ENV,"):
        _, key, value = line.split(",", 2)
        assert key not in environment
        environment[key] = value
        line = stream.readline().decode("ascii").strip()

    kind, clock, count, chunks, passes = line.split(",")
    assert kind == "START" and tuple(map(int, (count, chunks, passes))) == (IMAGES, BATCH, REPEATS)
    if serial_device:
        assert int(clock) == 150_000_000
        environment["clock_hz"] = int(clock)
        environment["board"] = "Raspberry Pi Pico 2"
        environment.setdefault("kernel", "Thumb-2 SMLAD")

    counts = tuple(map(int, environment.get("core_counts", "1 2").split()))
    assert len(counts) == 2 and 1 <= counts[0] < counts[1] <= 4
    cases = {str(cores): {"runs": []} for cores in counts}
    for trial in range(REPEATS):
        batch_times = [[], []]
        for first in range(0, IMAGES, BATCH):
            end = min(first + BATCH, IMAGES)
            rows = end - first
            pixels = image_data[first * PIXELS:end * PIXELS]
            if serial_device:
                assert stream.write(pixels) == len(pixels)
                stream.flush()
            line = stream.readline().decode("ascii").strip()
            fields = line.split(",")
            if fields[0] == "ERROR":
                raise RuntimeError(line)
            tag, number, index, length, crc, *timings = fields
            assert tag == "CHUNK" and tuple(map(int, (number, index, length))) == (trial, first, rows)
            assert int(crc, 16) == crc32(pixels)
            assert len(timings) == len(counts)
            for j, elapsed in enumerate(timings):
                assert int(elapsed) > 0
                batch_times[j].append(int(elapsed))
                actual = read_exact(stream, rows)
                actual_scores = read_exact(stream, rows * CLASSES * 4)
                assert actual == predictions[first:end], (trial, counts[j], first, "labels")
                assert actual_scores == scores[first * CLASSES * 4:end * CLASSES * 4], (trial, counts[j], first, "scores")
            if end == IMAGES or end % 2048 == 0:
                print(f"{environment.get('board', 'Benchmark')} pass {trial + 1}/{REPEATS}: "
                      f"{end:,}/{IMAGES:,} images verified on {counts[0]} and {counts[1]} cores", flush=True)

        for j, values in enumerate(batch_times):
            cases[str(counts[j])]["runs"].append({"batch_ns": values, "total_ns": sum(values)})
        print("Pass timings", *(f"{counts[j]} core(s) {sum(values) / 1e9:.6f} s"
                               for j, values in enumerate(batch_times)), flush=True)

    assert stream.readline().strip() == b"DONE"
    correct = sum(a == b for a, b in zip(predictions, truth))
    for cores, result in cases.items():
        result["active_cores"] = int(cores)
        result["correct"] = correct
        result["labels_matching_reference_per_run"] = IMAGES
        result["scores_matching_reference_per_run"] = IMAGES * CLASSES
        result["median_inference_seconds"] = median(r["total_ns"] for r in result["runs"]) / 1e9
    result = {"environment": environment, "training_images": 60000, "test_images": IMAGES,
              "batch_images": BATCH, "repeats": REPEATS, "test_pixels_sha256": sha256(image_data).hexdigest(),
              "scores_i32le_sha256": sha256(scores).hexdigest(), "predictions": list(predictions),
              "cases": cases}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    prep = command.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("assets", type=Path)
    for action in ("pico", "linux"):
        collect_args = command.add_parser(action)
        collect_args.add_argument("input")
        collect_args.add_argument("assets", type=Path)
        collect_args.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.archive, args.assets)
    elif args.action == "pico":
        import serial

        with serial.Serial(args.input, 115200, timeout=8, write_timeout=20) as stream:
            collect(stream, True, args.assets, args.output)
    else:
        with Path(args.input).open("rb") as stream:
            collect(stream, False, args.assets, args.output)


if __name__ == "__main__":
    main()
