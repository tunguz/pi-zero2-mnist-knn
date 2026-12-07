"""Build and time the float32 assembly fit on 32-bit Raspberry Pi OS.

Keep knn5_mnist_fit_f32_neon.S beside this file. Run on the Pi with
    python3 benchmark_knn5_mnist_fit_f32.py ~/datasets/mnist/mnist.npz
Only Python's standard library and GCC are needed.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
from pathlib import Path
import platform
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile


ROWS = 60_000
PIXELS = 28 * 28
FLOAT_SIZE = ct.sizeof(ct.c_float)
MIB = 1024**2
SOURCE = Path(__file__).resolve().with_name("knn5_mnist_fit_f32_neon.S")


class FittedModel(ct.Structure):
    _fields_ = [("images", ct.c_void_p), ("labels", ct.c_void_p),
                ("norms", ct.c_void_p), ("n_train", ct.c_uint32)]


def proc_kib(path, field):
    for line in Path(path).read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"{field} missing from {path}")


def load_functions(directory):
    shared_library = Path(directory) / "fit_f32.so"
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-marm", "-mcpu=cortex-a53", "-mfpu=neon-vfpv4",
         str(SOURCE), "-o", str(shared_library)],
        check=True,
    )
    library = ct.CDLL(str(shared_library))
    expand = library.knn5_mnist_expand_f32
    expand.argtypes = [ct.c_char_p, ct.c_uint32, ct.POINTER(ct.c_float), ct.c_void_p]
    expand.restype = None
    fit = library.knn5_mnist_fit_f32
    fit.argtypes = [ct.POINTER(FittedModel), ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
    fit.restype = ct.c_int
    return expand, fit


def read_exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise ValueError("Truncated NPY member")
    return data


def check_npy_header(source, dtype, shape):
    if read_exact(source, 6) != b"\x93NUMPY":
        raise ValueError("Expected an NPY member")
    version = read_exact(source, 2)
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError(f"Unsupported NPY version: {list(version)}")
    width = 2 if version[0] == 1 else 4
    length = int.from_bytes(read_exact(source, width), "little")
    header = ast.literal_eval(read_exact(source, length).decode("utf-8"))
    if header != {"descr": dtype, "fortran_order": False, "shape": shape}:
        raise ValueError(f"Expected C-order {dtype} array with shape {shape}")


def load_data(path, expand):
    available = proc_kib("/proc/meminfo", "MemAvailable") * 1024
    image_bytes = ROWS * PIXELS * FLOAT_SIZE
    print(f"Available memory before loading: {available / MIB:.1f} MiB", flush=True)
    if available < image_bytes + 20 * MIB:
        raise RuntimeError("Insufficient RAM for the float32 matrix with 20 MiB of headroom")

    # Stream through a small byte buffer directly into one anonymous RAM array.
    images = (ct.c_float * (ROWS * PIXELS))()
    labels = (ct.c_uint8 * ROWS)()
    image_address = ct.addressof(images)
    pixel_table = (ct.c_float * 256)(*(pixel / 255 for pixel in range(256)))
    with ZipFile(path) as archive:
        with archive.open("Xtr.npy") as source:
            check_npy_header(source, "|u1", (ROWS, PIXELS))
            for row in range(0, ROWS, 512):
                count = min(512, ROWS - row) * PIXELS
                pixels = read_exact(source, count)
                expand(pixels, count, pixel_table, image_address + row * PIXELS * FLOAT_SIZE)
            if source.read(1):
                raise ValueError("Unexpected extra training image data")
        with archive.open("ytr.npy") as source:
            check_npy_header(source, "<i8", (ROWS,))
            raw_labels = read_exact(source, ROWS * 8)
            for row, (label,) in enumerate(struct.iter_unpack("<q", raw_labels)):
                if not 0 <= label <= 9:
                    raise ValueError("Expected digit labels in the range 0–9")
                labels[row] = label
            if source.read(1):
                raise ValueError("Unexpected extra training label data")
    return images, labels


def fit_block(fit, images, labels, norms, start, stop):
    image_pointer = ct.addressof(images) + start * PIXELS * FLOAT_SIZE
    label_pointer = ct.addressof(labels) + start
    norm_pointer = ct.addressof(norms) + start * FLOAT_SIZE
    model = FittedModel()
    if fit(ct.byref(model), image_pointer, label_pointer, stop - start, norm_pointer):
        raise ValueError("Assembly fit rejected an invalid label or nonfinite norm")
    if (model.images, model.labels, model.norms, model.n_train) != (
        image_pointer, label_pointer, norm_pointer, stop - start,
    ):
        raise RuntimeError("The fitted model did not retain the original training buffers")
    return model


def fit_model(fit, images, labels, workers, pool):
    start = perf_counter()
    norms = (ct.c_float * ROWS)()
    if workers == 1:
        model = fit_block(fit, images, labels, norms, 0, ROWS)
    else:
        step = ROWS // workers
        tasks = [pool.submit(fit_block, fit, images, labels, norms, i * step, (i + 1) * step)
                 for i in range(1, workers)]
        try:
            fit_block(fit, images, labels, norms, 0, step)
        finally:
            for task in tasks:
                task.result()
        model = FittedModel(ct.addressof(images), ct.addressof(labels), ct.addressof(norms), ROWS)
    elapsed = perf_counter() - start
    return elapsed, model, norms


def verify_fixtures(expand, fit):
    unit = (ct.c_float * 256)(*(x / 255 for x in range(256)))
    sample = (ct.c_float * (5 * PIXELS))()
    labels = (ct.c_uint8 * 5)(0, 1, 2, 3, 4)
    norms = (ct.c_float * 5)()
    expand(bytes([0, 128, 255]), 3, unit, ct.addressof(sample))
    assert list(sample[:3]) == [unit[0], unit[128], unit[255]]
    sample[PIXELS] = 3.0
    sample[PIXELS + 1] = 4.0
    model = fit_block(fit, sample, labels, norms, 0, 5)
    assert math.isclose(norms[0], unit[128] ** 2 + 1, rel_tol=1e-6)
    assert list(norms[1:]) == [25.0, 0.0, 0.0, 0.0]
    original = bytes(model)
    trial_norms = (ct.c_float * 5)()
    for invalid in (float("nan"), float("inf"), 3e38):
        sample[-1] = invalid
        assert fit(ct.byref(model), ct.addressof(sample), ct.addressof(labels), 5, ct.addressof(trial_norms)) == -1
        assert bytes(model) == original
    sample[-1] = 0.0
    labels[-1] = 10
    assert fit(ct.byref(model), ct.addressof(sample), ct.addressof(labels), 5, ct.addressof(trial_norms)) == -1
    assert bytes(model) == original
    print("Assembly checks passed: conversion, known norms, invalid labels, and nonfinite data.", flush=True)


def benchmark(fit, images, labels, workers, repeats):
    with ThreadPoolExecutor(max_workers=max(1, workers - 1)) as pool:
        seconds = []
        expected = None
        for run in range(repeats):
            elapsed, model, norms = fit_model(fit, images, labels, workers, pool)
            seconds.append(elapsed)
            encoded = bytes(norms)
            if expected is None:
                expected = encoded
                for row in range(0, ROWS, 4096):
                    pixels = images[row * PIXELS:(row + 1) * PIXELS]
                    reference = math.fsum(value * value for value in pixels)
                    if not math.isclose(norms[row], reference, rel_tol=3e-6, abs_tol=1e-6):
                        raise RuntimeError(f"Incorrect squared norm for row {row}")
            elif encoded != expected:
                raise RuntimeError("Repeated fits produced different norms")
            assert model.n_train == ROWS and model.images == ct.addressof(images)
            print(f"Run {run + 1} ({workers} workers): {elapsed * 1000:.2f} ms", flush=True)
    total_bytes = ct.sizeof(images) + ct.sizeof(labels) + ct.sizeof(norms) + ct.sizeof(model)
    swap = proc_kib("/proc/self/status", "VmSwap")
    if swap:
        raise RuntimeError(f"Benchmark used {swap} KiB of swap")
    print(f"Median fit: {median(seconds) * 1000:.2f} ms; range {min(seconds)*1000:.2f}–{max(seconds)*1000:.2f} ms")
    print(f"{ROWS:,} float32 images, labels, and norms: {total_bytes / MIB:.2f} MiB; swap: {swap} KiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if platform.system() != "Linux" or ct.sizeof(ct.c_void_p) != 4:
        parser.error("run on 32-bit Arm Linux with NEON and VFPv4")
    with TemporaryDirectory(prefix="mnist-knn5-f32-") as directory:
        expand, fit = load_functions(directory)
        verify_fixtures(expand, fit)
        start = perf_counter()
        images, labels = load_data(args.dataset, expand)
        print(f"Float32 data preparation: {perf_counter() - start:.2f} s", flush=True)
        benchmark(fit, images, labels, args.workers, args.repeats)


if __name__ == "__main__":
    main()
