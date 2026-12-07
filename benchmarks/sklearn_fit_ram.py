"""Time scikit-learn brute-force Euclidean 5-NN fits on the Pi."""

import argparse
import ctypes as ct
import gc
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_knn5_mnist_fit_f32 import load_data, load_functions, proc_kib


def fit(train, labels, jobs):
    model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=jobs)
    start = perf_counter()
    model.fit(train, labels)
    elapsed = (perf_counter() - start) * 1000
    assert model.n_samples_fit_ == 60_000 and model._fit_X.dtype == train.dtype
    assert np.shares_memory(model._fit_X, train)
    return elapsed


def benchmark(train, labels, cases, repeats):
    assert train.shape == (60_000, 784) and train.flags.c_contiguous
    assert labels.shape == (60_000,)
    times = {jobs: [] for jobs in cases}
    for jobs in cases:
        fit(train, labels, jobs)
    for run in range(repeats):
        offset = run % len(cases)
        for jobs in cases[offset:] + cases[:offset]:
            times[jobs].append(fit(train, labels, jobs))
    for jobs, runs in times.items():
        print(f"{train.dtype} n_jobs={jobs}: median {median(runs):.3f} ms, "
              f"range {min(runs):.3f}–{max(runs):.3f} ms")
    swap = proc_kib("/proc/self/status", "VmSwap")
    if swap:
        raise RuntimeError(f"Benchmark process used {swap} KiB of swap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--dtype", choices=("uint8", "float32", "both"), default="both")
    parser.add_argument("--label-dtype", choices=("uint8", "int64"), default="uint8")
    parser.add_argument("--n-jobs", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--core", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.n_jobs) < 1 or len(set(args.n_jobs)) != len(args.n_jobs):
        parser.error("repeats and distinct n_jobs values must be positive")
    os.sched_setaffinity(0, {args.core})
    print(f"scikit-learn {sklearn.__version__}; pinned to CPU {args.core}")
    if args.dtype in ("uint8", "both"):
        with np.load(args.dataset, allow_pickle=False) as archive:
            images = archive["Xtr"]
            labels = np.ascontiguousarray(archive["ytr"], dtype=args.label_dtype)
        assert images.dtype == np.uint8 and images.flags.owndata
        benchmark(images, labels, args.n_jobs, args.repeats)
        del images, labels
        gc.collect()
        ct.CDLL(None).malloc_trim(0)
    if args.dtype in ("float32", "both"):
        with TemporaryDirectory(prefix="mnist-sklearn-fit-") as scratch:
            expand, _ = load_functions(scratch)
            storage, raw_labels = load_data(args.dataset, expand)
            images = np.ctypeslib.as_array(storage).reshape(60_000, 784)
            labels = np.ascontiguousarray(np.ctypeslib.as_array(raw_labels), dtype=args.label_dtype)
            benchmark(images, labels, args.n_jobs, args.repeats)


if __name__ == "__main__":
    main()
