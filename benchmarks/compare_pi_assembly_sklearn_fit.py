import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
import sklearn
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_knn5_mnist as u8
import benchmark_knn5_mnist_fit_f32 as f32


def sklearn_fit(train, labels):
    model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
    start = perf_counter()
    model.fit(train, labels)
    elapsed = perf_counter() - start
    assert model.n_samples_fit_ == 60000 and model._fit_X.dtype == train.dtype
    assert np.shares_memory(model._fit_X, train)
    return elapsed


def compare(train, labels, assembly_fits):
    assert train.shape == (60000, 784) and train.flags.c_contiguous
    assert labels.dtype == np.uint8 and labels.shape == (60000,)
    _, model, norms = assembly_fits["assembly with norms"]()
    assert model.images == train.ctypes.data and model.n_train == len(train)
    expected = bytes(norms)
    rows = np.arange(0, len(train), 4096)
    sample = train[rows].astype(np.float64)
    np.testing.assert_allclose(np.asarray(norms)[rows], (sample * sample).sum(axis=1), rtol=3e-6, atol=1e-6)
    for _ in range(2):
        sklearn_fit(train, labels)
        for fit in assembly_fits.values():
            fit()
    results = {name: [] for name in (*assembly_fits, "scikit-learn")}
    major_faults = dict.fromkeys(results, 0)
    names = list(results)
    for run in range(9):
        order = names[run % len(names):] + names[:run % len(names)]
        for method in order:
            before = getrusage(RUSAGE_SELF).ru_majflt
            if method in assembly_fits:
                elapsed, model, norms = assembly_fits[method]()
                assert model.images == train.ctypes.data and model.n_train == len(train)
                if method == "zero-copy assembly":
                    assert norms is None and model.norms is None
                else:
                    assert bytes(norms) == expected
            else:
                elapsed = sklearn_fit(train, labels)
            major_faults[method] += getrusage(RUSAGE_SELF).ru_majflt - before
            results[method].append(elapsed * 1000)
    for method, runs in results.items():
        print(f"{train.dtype} {method}: median {median(runs):.3f} ms, range {min(runs):.3f}–{max(runs):.3f} ms; major faults {major_faults[method]}")
        print("  " + ", ".join(f"{value:.3f}" for value in runs))
    swap = f32.proc_kib("/proc/self/status", "VmSwap")
    assert swap == 0
    print(f"{train.dtype} process swap: {swap} KiB", flush=True)


def compare_uint8(dataset, fit, worker):
    with np.load(dataset, allow_pickle=False) as archive:
        train = archive["Xtr"]
        labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
    assert train.dtype == np.uint8 and train.flags.owndata
    assert np.array_equal(np.unique(labels), np.arange(10))
    sample_rows = [0, 12345, 59999]
    pixels = train[sample_rows].astype(np.float32) / np.float32(255)
    compare(train, labels, {
        "zero-copy assembly": lambda: u8.fit_model(fit, train, labels, prepare_norms=False),
        "assembly with norms": lambda: u8.fit_model(fit, train, labels, worker),
    })
    return labels, sample_rows, pixels


parser = argparse.ArgumentParser(description="Compare the assembly and scikit-learn fits.")
parser.add_argument("dataset", type=Path)
parser.add_argument("--assembly-workers", type=int, choices=(1, 2), default=2)
args = parser.parse_args()
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) == 4
main_cpu, second_cpu = cpus[-2:]
os.sched_setaffinity(0, {main_cpu})
assembly_cores = [main_cpu] if args.assembly_workers == 1 else [main_cpu, second_cpu]
print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}; assembly on {assembly_cores}, scikit-learn on {[main_cpu]}")
print("Nine fits per case after warm-up with alternating implementation order.")
worker_context = nullcontext()
if args.assembly_workers == 2:
    worker_context = ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, {second_cpu}))
with TemporaryDirectory(prefix="knn5-u8-compare-") as build_u8, TemporaryDirectory(prefix="knn5-f32-compare-") as build_f32, worker_context as worker:
    _, (fit_u8, *_) = u8.load_functions(build_u8)
    expand, fit_f32 = f32.load_functions(build_f32)
    labels, rows, pixels = compare_uint8(args.dataset, fit_u8, worker)
    gc.collect()
    ct.CDLL(None).malloc_trim(0)
    storage, stored_labels = f32.load_data(args.dataset, expand)
    normalized = np.ctypeslib.as_array(storage).reshape(60000, 784)
    float_labels = np.ctypeslib.as_array(stored_labels)
    assert normalized.dtype == np.float32 and normalized.ctypes.data == ct.addressof(storage)
    np.testing.assert_array_equal(normalized[rows], pixels)
    np.testing.assert_array_equal(float_labels, labels)
    compare(normalized, float_labels, {
        "assembly with norms": lambda: f32.fit_model(fit_f32, storage, stored_labels, args.assembly_workers, worker),
    })
