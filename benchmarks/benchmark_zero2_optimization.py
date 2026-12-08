"""Compare the ARM32 optimized and original MNIST kernels on one Pi Zero 2 W."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from functools import partial
import gc
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


CPUS = (2, 3, 1, 0)
SMALL_SIZES = (1, 16, 128)
BATCH = 64
VERSIONS = ("original", "optimized")
UINT8 = ("Assembly uint8, no norms", "Assembly uint8, prepared norms")
FLOAT32 = "Assembly float32"
ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_results(path, results):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(path)


def require_no_swap():
    status = Path("/proc/self/status").read_text().splitlines()
    swap = next(int(line.split()[1]) for line in status if line.startswith("VmSwap:"))
    if swap:
        raise RuntimeError(f"Benchmark process used {swap} KiB of swap")


def measure_fit(name, fitters, results):
    samples = {version: [] for version in VERSIONS}
    for run in range(11):
        order = VERSIONS if run % 2 == 0 else VERSIONS[::-1]
        payloads = {}
        for version in order:
            elapsed, _, norms = fitters[version]()
            payloads[version] = None if norms is None else bytes(norms)
            if run >= 2:
                samples[version].append(elapsed)
        assert payloads["original"] == payloads["optimized"], name
    results["fit"][name] = samples
    print(f"{name}, fit, original {median(samples['original'])*1000:.3f} ms, "
          f"optimized {median(samples['optimized'])*1000:.3f} ms", flush=True)
    require_no_swap()


def predict(predictor, model, queries):
    output = np.empty(len(queries), dtype=np.uint8)
    if predictor(ct.byref(model), queries, len(queries), output):
        raise RuntimeError("Native prediction failed")
    return output


def time_batch(name, predictor, queries, pools):
    output = np.empty(len(queries), dtype=np.uint8)
    start = last_report = perf_counter()
    for first in range(0, len(queries), BATCH * len(CPUS)):
        parts = [slice(offset, min(offset + BATCH, len(queries)))
                 for offset in range(first, min(first + BATCH * len(CPUS), len(queries)), BATCH)]
        jobs = [(part, pool.submit(predictor, queries[part])) for pool, part in zip(pools, parts[1:])]
        try:
            output[parts[0]] = predictor(queries[parts[0]])
        finally:
            for part, job in jobs:
                output[part] = job.result()
        now = perf_counter()
        done = parts[-1].stop
        if now - last_report >= 55 or done == len(queries):
            print(f"{name}, optimized {done}/{len(queries)} images in {now-start:.1f} s", flush=True)
            require_no_swap()
            last_report = now
    return perf_counter() - start, output


def measure_inference(name, predictors, queries, truth, pools, results, historical, output):
    records = {}
    results["inference"][name] = records
    for size in SMALL_SIZES:
        samples = {version: [] for version in VERSIONS}
        predictions = {}
        for predictor in predictors.values():
            predictor(queries[:1])
        for run in range(3):
            order = VERSIONS if run % 2 == 0 else VERSIONS[::-1]
            for version in order:
                start = perf_counter()
                estimated = predictors[version](queries[:size])
                samples[version].append(perf_counter() - start)
                if version in predictions:
                    np.testing.assert_array_equal(estimated, predictions[version])
                predictions[version] = estimated
            np.testing.assert_array_equal(predictions["original"], predictions["optimized"])
        require_no_swap()
        correct = int(np.count_nonzero(predictions["optimized"] == truth[:size]))
        records[str(size)] = {"correct": correct, "seconds": samples,
                              "predictions": predictions["optimized"].tolist()}
        write_results(output, results)
        print(f"{name}, {size} images, original {median(samples['original']):.4f} s, "
              f"optimized {median(samples['optimized']):.4f} s, {correct}/{size} correct", flush=True)

    if historical is not None:
        print(f"{name}, starting full optimized test set", flush=True)
        elapsed, estimated = time_batch(name, predictors["optimized"], queries, pools)
        original = historical[name][str(len(queries))]
        np.testing.assert_array_equal(estimated, original["predictions"])
        correct = int(np.count_nonzero(estimated == truth))
        assert correct == original["correct"]
        records[str(len(queries))] = {"correct": correct, "seconds": {
            "original": original["seconds"], "optimized": [elapsed]},
            "historical_original": True, "predictions": estimated.tolist()}
        write_results(output, results)


def benchmark_uint8(dataset, modules, queries, truth, pools, results, historical, output):
    with np.load(dataset, allow_pickle=False) as archive:
        train = archive["Xtr"]
        labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
    assert train.dtype == np.uint8 and train.shape == (60_000, 784)
    with ExitStack() as stack:
        libraries = {}
        for version, module in modules.items():
            scratch = stack.enter_context(TemporaryDirectory(prefix=f"zero2-{version}-"))
            _, libraries[version] = module.load_functions(scratch)
        for name, prepared in zip(UINT8, (False, True)):
            fitters = {version: partial(module.fit_model, libraries[version][0], train, labels,
                                        prepare_norms=prepared)
                       for version, module in modules.items()}
            measure_fit(name, fitters, results)
            fitted = {version: fit() for version, fit in fitters.items()}
            predictors = {version: partial(predict, libraries[version][2], fit[1])
                          for version, fit in fitted.items()}
            measure_inference(name, predictors, queries, truth, pools, results, historical, output)


def benchmark_float32(dataset, modules, queries, truth, pools, results, historical, output):
    with ExitStack() as stack:
        fitters, predictors, searches, directories = {}, {}, {}, {}
        for version, module in modules.items():
            scratch = stack.enter_context(TemporaryDirectory(prefix=f"zero2-{version}-"))
            directories[version] = Path(scratch)
            expand, fitters[version] = module.load_functions(scratch)
            if version == "original":
                train, labels = module.load_data(dataset, expand)
        fitters = {version: partial(module.fit_model, fitters[version], train, labels, 1, None)
                   for version, module in modules.items()}
        measure_fit(FLOAT32, fitters, results)
        fitted = {version: fit() for version, fit in fitters.items()}
        inputs = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        predictions = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        indices_type = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
        for version, directory in directories.items():
            library = ct.CDLL(str(directory / "fit_f32.so"))
            model = fitted[version][1]
            inference = library.knn5_mnist_predict_f32
            inference.argtypes = [ct.POINTER(type(model)), inputs, ct.c_uint32, predictions]
            inference.restype = ct.c_int
            predictors[version] = partial(predict, inference, model)
            search = library.knn5_mnist_neighbors_f32
            search.argtypes = [ct.POINTER(type(model)), inputs, ct.c_uint32, indices_type, inputs]
            search.restype = ct.c_int
            searches[version] = partial(search, ct.byref(model))
        queries = np.divide(queries, np.float32(255), dtype=np.float32)
        measure_inference(FLOAT32, predictors, queries, truth, pools, results, historical, output)
        ordered_neighbors = []
        for search in searches.values():
            indices = np.empty((64, 5), dtype=np.uint32)
            distances = np.empty((64, 5), dtype=np.float32)
            assert search(queries[:64], 64, indices, distances) == 0
            ordered_neighbors.append((indices, distances))
        np.testing.assert_array_equal(ordered_neighbors[0][0], ordered_neighbors[1][0])
        np.testing.assert_array_equal(ordered_neighbors[0][1], ordered_neighbors[1][1])
        results["verified_float32_neighbors"] = 320
        write_results(output, results)
        print("Float32 matched all 320 ordered neighbor indices and squared distances.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Checkout of the original ARM32 code")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", type=Path,
                        help="Include full optimized inference and compare to the archived original full run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output filename")
    historical = json.loads(args.historical.read_text()) if args.historical else None
    folders = {"original": args.baseline, "optimized": ROOT}
    assert set(CPUS) == os.sched_getaffinity(0)
    os.sched_setaffinity(0, {CPUS[0]})
    with np.load(args.dataset, allow_pickle=False) as archive:
        queries, truth = archive["Xte"], archive["yte"]
    assert queries.shape == (10_000, 784) and truth.shape == (10_000,)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {"fit": {}, "inference": {}}
    with ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity,
                                                        initargs=(0, {cpu}))) for cpu in CPUS[1:]]
        for module, benchmark in (("benchmark_knn5_mnist", benchmark_uint8),
                                  ("benchmark_knn5_mnist_fit_f32", benchmark_float32)):
            modules = {version: load_module(folder / f"{module}.py", f"{version}_{module}")
                       for version, folder in folders.items()}
            benchmark(args.dataset, modules, queries, truth, pools, results, historical, args.output)
            gc.collect()
            ct.CDLL(None).malloc_trim(0)
    require_no_swap()
    print("Complete. Zero swap used.", flush=True)


if __name__ == "__main__":
    main()
