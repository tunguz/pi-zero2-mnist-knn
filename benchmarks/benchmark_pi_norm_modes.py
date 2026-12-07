import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import gc
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_knn5_mnist as u8
import benchmark_knn5_mnist_fit_f32 as f32

ROWS = 60_000
PIXELS = 784
RUNS = 9


def ranges(workers):
    return [(i * ROWS // workers, (i + 1) * ROWS // workers) for i in range(workers)]


def run_partitions(operation, workers, pools):
    partitions = ranges(workers)
    jobs = [pool.submit(operation, start, stop)
            for pool, (start, stop) in zip(pools, partitions[1:])]
    try:
        operation(*partitions[0])
    finally:
        for job in jobs:
            job.result()


def check_pointer(model, train_pointer, norm_pointer):
    if (model.images, model.norms, model.n_train) != (train_pointer, norm_pointer, ROWS):
        raise RuntimeError("Model pointers or row count changed during fit")


def trial_uint8(train, labels, fit, prepare, mode, workers, pools):
    train_pointer = train.ctypes.data
    label_pointer = labels.ctypes.data
    start = perf_counter()
    if mode == "deferred":
        model = u8.fit_partition(fit, train, labels, None)
        fit_end = perf_counter()
        norms = np.empty(ROWS, dtype=np.uint32)

        def prepare_block(first, last):
            shard = u8.FittedModel(train_pointer + first * PIXELS, label_pointer + first, None, last - first)
            if prepare(ct.byref(shard), norms[first:last]):
                raise RuntimeError("Native norm preparation failed")

        run_partitions(prepare_block, workers, pools)
        model.norms = norms.ctypes.data
    else:
        norms = np.empty(ROWS, dtype=np.uint32) if mode == "eager" else None
        norm_pointer = None if norms is None else norms.ctypes.data
        if workers == 1:
            model = u8.fit_partition(fit, train, labels, norms)
        else:
            def fit_block(first, last):
                block_norms = None if norms is None else norms[first:last]
                u8.fit_partition(fit, train[first:last], labels[first:last], block_norms)

            run_partitions(fit_block, workers, pools)
            model = u8.FittedModel(train_pointer, label_pointer, norm_pointer, ROWS)
        fit_end = perf_counter()
    end = perf_counter()
    check_pointer(model, train_pointer, None if norms is None else norms.ctypes.data)
    return fit_end - start, end - fit_end, end - start, norms


def trial_float32(images, labels, fit, workers, pools):
    image_pointer = ct.addressof(images)
    start = perf_counter()
    norms = (ct.c_float * ROWS)()
    if workers == 1:
        model = f32.fit_block(fit, images, labels, norms, 0, ROWS)
    else:
        def fit_block(first, last):
            f32.fit_block(fit, images, labels, norms, first, last)

        run_partitions(fit_block, workers, pools)
        model = f32.FittedModel(image_pointer, ct.addressof(labels), ct.addressof(norms), ROWS)
    elapsed = perf_counter() - start
    check_pointer(model, image_pointer, ct.addressof(norms))
    return elapsed, 0.0, elapsed, norms


def benchmark(cases, trial, expected):
    def verify(mode, norms):
        if mode == "none":
            assert norms is None
        else:
            assert bytes(norms) == expected, (mode, "Norms differ from serial reference")

    for case in cases:
        verify(case[0], trial(*case)[3])
    results = {case: [] for case in cases}
    faults = dict.fromkeys(cases, 0)
    for run in range(RUNS):
        # Move each case's position and reverse the order on alternating passes.
        order = cases[run % len(cases):] + cases[:run % len(cases)]
        if run % 2:
            order.reverse()
        for case in order:
            before = getrusage(RUSAGE_SELF).ru_majflt
            fit, prep, elapsed, norms = trial(*case)
            faults[case] += getrusage(RUSAGE_SELF).ru_majflt - before
            verify(case[0], norms)
            results[case].append((fit * 1000, prep * 1000, elapsed * 1000))
    for (mode, workers), runs in results.items():
        fit, prep, elapsed = zip(*runs)
        print(f"{mode:8} {workers} workers | fit {median(fit):7.3f} ms | prep {median(prep):7.3f} ms | "
              f"total {median(elapsed):7.3f} ms [{min(elapsed):.3f}, {max(elapsed):.3f}] | "
              f"major faults {faults[mode, workers]}")
    swap = f32.proc_kib("/proc/self/status", "VmSwap")
    print(f"Serial norms matched for all prepared cases; swap {swap} KiB.", flush=True)
    if swap:
        raise RuntimeError("Benchmark process used swap")


def benchmark_uint8(dataset, fit, prepare, pools):
    with np.load(dataset, allow_pickle=False) as archive:
        train = archive["Xtr"]
        labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
    assert train.dtype == np.uint8 and train.shape == (ROWS, PIXELS)
    assert train.flags.owndata and train.flags.c_contiguous
    reference = np.empty(ROWS, dtype=np.uint32)
    u8.fit_partition(fit, train, labels, reference)
    print("\nuint8 fits", flush=True)
    cases = [(mode, count) for mode in ("none", "eager", "deferred") for count in (1, 2, 3, 4)]
    benchmark(cases, lambda mode, count: trial_uint8(train, labels, fit, prepare, mode, count, pools), bytes(reference))
    samples = [0, 12345, 59999]
    return labels, samples, train[samples].astype(np.float32) / np.float32(255)


def main():
    parser = argparse.ArgumentParser(description="Compare one through four workers and norm modes.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    cpus = (2, 3, 1, 0)
    assert set(cpus) == os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpus[0]})
    print(f"Pinned core order: {cpus}; {RUNS} timed fits per case after warm-up.", flush=True)
    with ExitStack() as stack:
        scratch_u8 = stack.enter_context(TemporaryDirectory(prefix="knn5-u8-multicore-"))
        scratch_f32 = stack.enter_context(TemporaryDirectory(prefix="knn5-f32-multicore-"))
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, {cpu})))
                 for cpu in cpus[1:]]
        _, (fit, _, _, prepare) = u8.load_functions(scratch_u8)
        expand, fit_f32 = f32.load_functions(scratch_f32)
        labels, samples, pixels = benchmark_uint8(args.dataset, fit, prepare, pools)

        gc.collect()
        ct.CDLL(None).malloc_trim(0)
        images, f32_labels = f32.load_data(args.dataset, expand)
        normalized = np.ctypeslib.as_array(images).reshape(ROWS, PIXELS)
        np.testing.assert_array_equal(normalized[samples], pixels)
        np.testing.assert_array_equal(np.ctypeslib.as_array(f32_labels), labels)
        reference = (ct.c_float * ROWS)()
        f32.fit_block(fit_f32, images, f32_labels, reference, 0, ROWS)
        print("\nfloat32 fits", flush=True)
        cases = [("eager", count) for count in (1, 2, 3, 4)]
        benchmark(cases, lambda _mode, count: trial_float32(images, f32_labels, fit_f32, count, pools), bytes(reference))


if __name__ == "__main__":
    main()
