"""Build and benchmark in-memory exact 5-NN on 32-bit Raspberry Pi OS.

Put this file and the .S and .c sources in the same directory on the Pi, then run
``python3 benchmark_knn5_mnist.py ~/datasets/mnist/mnist.npz --fit-only``.
Add --prepare-norms to include index preparation in fit. Omit --fit-only
to time predictions as well. Requires GCC and NumPy.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import partial
from pathlib import Path
import platform
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


PIXELS = 28 * 28
K = 5
SOURCE_DIR = Path(__file__).resolve().parent
UINT8_ARRAY = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
UINT32_ARRAY = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")


class FittedModel(ct.Structure):
    _fields_ = [("images", ct.c_void_p), ("labels", ct.c_void_p),
                ("norms", ct.c_void_p), ("n_train", ct.c_uint32)]


def load_functions(build_dir):
    library = Path(build_dir) / "knn5.so"
    subprocess.run(
        ["gcc", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         "-marm", "-mcpu=cortex-a53", "-mfpu=neon", "-Wl,-Bsymbolic-functions",
         str(SOURCE_DIR / "knn5_mnist_neon.S"),
         str(SOURCE_DIR / "knn5_mnist_project.c"),
         str(SOURCE_DIR / "knn5_mnist_reference.c"), "-lm", "-o", str(library)],
        check=True,
    )
    library = ct.CDLL(str(library))
    functions = {}
    for name, suffix in (("NEON assembly", ""), ("Optimized C", "_c")):
        search = getattr(library, "knn5_mnist_neighbors" + suffix)
        search.argtypes = [UINT8_ARRAY, ct.c_uint32, UINT8_ARRAY, UINT32_ARRAY, UINT32_ARRAY]
        search.restype = ct.c_int
        predict = getattr(library, "knn5_mnist_predict" + suffix)
        predict.argtypes = [UINT8_ARRAY, ct.c_uint32, UINT8_ARRAY, UINT8_ARRAY,
                            ct.c_uint32, UINT8_ARRAY]
        predict.restype = ct.c_int
        functions[name] = (search, predict)
    fit = library.knn5_mnist_fit
    fit.argtypes = [ct.POINTER(FittedModel), UINT8_ARRAY, UINT8_ARRAY, ct.c_uint32, ct.c_void_p]
    fit.restype = ct.c_int
    prepare = library.knn5_mnist_prepare
    prepare.argtypes = [ct.POINTER(FittedModel), UINT32_ARRAY]
    prepare.restype = ct.c_int
    fitted_search = library.knn5_mnist_neighbors_fitted
    fitted_search.argtypes = [ct.POINTER(FittedModel), UINT8_ARRAY, UINT32_ARRAY, UINT32_ARRAY]
    fitted_search.restype = ct.c_int
    fitted_predict = library.knn5_mnist_predict_fitted
    fitted_predict.argtypes = [ct.POINTER(FittedModel), UINT8_ARRAY, ct.c_uint32, UINT8_ARRAY]
    fitted_predict.restype = ct.c_int
    return functions, (fit, fitted_search, fitted_predict, prepare)


def fit_partition(fit, train, labels, norms):
    model = FittedModel()
    norm_pointer = None if norms is None else norms.ctypes.data
    status = fit(ct.byref(model), train, labels, len(train), norm_pointer)
    if status:
        raise RuntimeError("Assembly fit failed")
    if (model.images, model.labels, model.norms, model.n_train) != (
        train.ctypes.data, labels.ctypes.data, norm_pointer, len(train),
    ):
        raise RuntimeError("The model did not retain the original training buffers")
    return model


def fit_model(fit, train, labels, pool=None, *, prepare_norms=True):
    start = perf_counter()
    if not prepare_norms:
        model = fit_partition(fit, train, labels, None)
        return perf_counter() - start, model, None
    norms = np.empty(len(train), dtype=np.uint32)
    if pool is None or len(train) < 2 * K:
        model = fit_partition(fit, train, labels, norms)
    else:
        # ctypes releases the GIL. Each core reads its own rows and writes
        # disjoint norms. The slices are views of the original arrays.
        middle = len(train) // 2
        second = pool.submit(fit_partition, fit, train[middle:], labels[middle:], norms[middle:])
        try:
            fit_partition(fit, train[:middle], labels[:middle], norms[:middle])
        finally:
            second.result()
        model = FittedModel(train.ctypes.data, labels.ctypes.data, norms.ctypes.data, len(train))
    elapsed = perf_counter() - start
    return elapsed, model, norms


def bind_raw(functions, train, labels):
    return {
        name: (partial(search, train, len(train)), partial(predict, train, len(train), labels))
        for name, (search, predict) in functions.items()
    }


def bind_fitted(prepared, model):
    _, search, predict, _ = prepared
    return partial(search, ct.byref(model)), partial(predict, ct.byref(model))


def neighbors(search, query):
    indices = np.empty(K, dtype=np.uint32)
    distances = np.empty(K, dtype=np.uint32)
    if search(query, indices, distances):
        raise RuntimeError("Neighbor search failed")
    return indices, distances


def predict_batch(predict, queries):
    output = np.empty(len(queries), dtype=np.uint8)
    start = perf_counter()
    status = predict(queries, len(queries), output)
    elapsed = perf_counter() - start
    if status:
        raise RuntimeError("Classification failed")
    return elapsed, output


def verify_against_numpy(functions, prepared, pool=None, *, check_predictions=True):
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=(529, PIXELS), dtype=np.uint8)
    buffer = np.empty(pixels.size + 1, dtype=np.uint8)
    unaligned = buffer[1:].reshape(pixels.shape)
    np.copyto(unaligned, pixels)
    cases = [
        (unaligned, rng.integers(0, 10, len(pixels), dtype=np.uint8), pixels[[0, 97, 528]]),
        (np.zeros((9, PIXELS), dtype=np.uint8), np.array([2, 1, 2, 1, 9, 9, 9, 9, 9], dtype=np.uint8),
         np.full((1, PIXELS), 255, dtype=np.uint8)),
    ]
    fit = prepared[0]
    prepare = prepared[3]
    for train, labels, queries in cases:
        _, model, norms = fit_model(fit, train, labels, pool)
        _, bare_model, no_norms = fit_model(fit, train, labels, prepare_norms=False)
        assert no_norms is None and bare_model.norms is None
        train_wide = train.astype(np.int32)
        np.testing.assert_array_equal(norms, np.sum(train_wide * train_wide, axis=1, dtype=np.uint32))
        classifiers = bind_raw(functions, train, labels)
        classifiers["Prepared NEON"] = bind_fitted(prepared, model)
        classifiers["Zero-copy NEON"] = bind_fitted(prepared, bare_model)
        for search, predict in classifiers.values():
            expected_labels = []
            for query in queries:
                difference = train_wide - query.astype(np.int32)
                distances = np.sum(difference * difference, axis=1, dtype=np.uint32)
                expected = np.argsort(distances, kind="stable")[:K]
                indices, actual = neighbors(search, query)
                np.testing.assert_array_equal(indices, expected)
                np.testing.assert_array_equal(actual, distances[expected])
                expected_labels.append(np.argmax(np.bincount(labels[expected], minlength=10)))
            if check_predictions:
                _, predicted = predict_batch(predict, queries)
                np.testing.assert_array_equal(predicted, expected_labels)
                rows = np.arange(67) % len(queries)
                _, batched = predict_batch(predict, queries[rows])
                np.testing.assert_array_equal(batched, np.asarray(expected_labels)[rows])
        deferred = np.empty_like(norms)
        assert prepare(ct.byref(bare_model), deferred) == 0
        assert bare_model.norms == deferred.ctypes.data
        np.testing.assert_array_equal(deferred, norms)
        saved_model, saved_norms = bytes(model), norms.copy()
        for index in (0, len(labels) - 1):
            invalid_labels = labels.copy()
            invalid_labels[index] = 10
            assert fit(ct.byref(model), train, invalid_labels, len(train), norms.ctypes.data) == -1
            assert fit(ct.byref(model), train, invalid_labels, len(train), None) == -1
            assert bytes(model) == saved_model
            np.testing.assert_array_equal(norms, saved_norms)
    print("Correctness checks passed: fit norms, failed fit, NumPy distances, unaligned input, and ties.", flush=True)


def benchmark_fit(prepared, train, labels, repeats, pool, prepare_norms):
    fit_times = []
    fit = prepared[0]
    workers = 2 if pool is not None and prepare_norms else 1
    mode = "prepared" if prepare_norms else "zero-copy"
    worker_label = "worker" if workers == 1 else "workers"
    print(f"{mode.capitalize()} assembly fit with {workers} {worker_label}.", flush=True)
    for run in range(repeats):
        elapsed, model, norms = fit_model(fit, train, labels, pool, prepare_norms=prepare_norms)
        fit_times.append(elapsed)
        print(f"Run {run + 1}, {mode} NEON fit: {elapsed * 1000:.3f} ms", flush=True)
    if norms is not None:
        sample = train[::4096].astype(np.int32)
        np.testing.assert_array_equal(norms[::4096], np.sum(sample * sample, axis=1, dtype=np.uint32))
    norm_bytes = norms.nbytes if norms is not None else 0
    model_bytes = train.nbytes + labels.nbytes + norm_bytes + ct.sizeof(model)
    print(f"Fit median {median(fit_times) * 1000:.3f} ms, range {min(fit_times) * 1000:.3f}–{max(fit_times) * 1000:.3f} ms")
    print(f"{len(train):,} images, labels and model: {model_bytes / 1024**2:.2f} MiB; norms: {norm_bytes / 1024:.1f} KiB.", flush=True)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmSwap:"):
            print(line, flush=True)
            if int(line.split()[1]):
                raise RuntimeError("Benchmark process used swap")
    return model, norms


def benchmark(functions, prepared, dataset, test_count, repeats, fit_repeats, pool, prepare_norms):
    with np.load(dataset, allow_pickle=False) as archive:
        train = np.ascontiguousarray(archive["Xtr"])
        labels = archive["ytr"]
        if test_count:
            queries = np.ascontiguousarray(archive["Xte"][:test_count])
            expected = archive["yte"][:test_count]
    if train.shape != (60_000, PIXELS) or train.dtype != np.uint8:
        raise ValueError("Expected all 60,000 MNIST training images as uint8 pixels")
    if labels.shape != (len(train),) or not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Expected one digit label per training image and all ten classes")
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    model, norms = benchmark_fit(prepared, train, labels, fit_repeats, pool, prepare_norms)
    if not test_count:
        return
    if queries.shape != (test_count, PIXELS) or queries.dtype != np.uint8 or len(expected) != test_count:
        raise ValueError("Expected the requested MNIST test images and labels")
    if norms is None:
        norms = np.empty(len(train), dtype=np.uint32)
        start = perf_counter()
        if prepared[3](ct.byref(model), norms):
            raise RuntimeError("Assembly norm preparation failed")
        print(f"Separate norm preparation: {(perf_counter() - start) * 1000:.2f} ms", flush=True)

    classifiers = bind_raw(functions, train, labels)
    classifiers["Prepared NEON"] = bind_fitted(prepared, model)
    c_search = classifiers["Optimized C"][0]
    for query in queries[:4]:
        actual_neighbors = neighbors(classifiers["Prepared NEON"][0], query)
        c_neighbors = neighbors(c_search, query)
        for actual, reference in zip(actual_neighbors, c_neighbors):
            np.testing.assert_array_equal(actual, reference)

    print(f"Benchmark: {len(train):,} training images, {len(queries):,} test images, one thread, {repeats} runs.", flush=True)
    timings = {name: [] for name in classifiers}
    for run in range(repeats):
        order = list(classifiers)
        if run % 2:
            order.reverse()
        results = {}
        for name in order:
            elapsed, results[name] = predict_batch(classifiers[name][1], queries)
            timings[name].append(elapsed)
            print(f"Run {run + 1}, {name}: {elapsed:.3f} s", flush=True)
        np.testing.assert_array_equal(results["NEON assembly"], results["Optimized C"])
        np.testing.assert_array_equal(results["Prepared NEON"], results["Optimized C"])

    c_time = median(timings["Optimized C"])
    assembly_time = median(timings["NEON assembly"])
    prepared_time = median(timings["Prepared NEON"])
    print(f"Prediction medians: prepared {prepared_time:.3f} s, raw assembly {assembly_time:.3f} s, C {c_time:.3f} s")
    correct = int(np.count_nonzero(results["Prepared NEON"] == expected))
    print(f"Identical predictions for all implementations; accuracy {correct}/{len(queries)}.")
    assert model.norms == norms.ctypes.data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--test-count", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fit-repeats", type=int, default=5)
    parser.add_argument("--fit-workers", type=int, choices=(1, 2), default=2,
                        help="Number of workers for --prepare-norms; zero-copy fit always uses one")
    parser.add_argument("--prepare-norms", action="store_true", help="Build the norm cache during fit")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.test_count <= 10_000 or min(args.repeats, args.fit_repeats) < 1:
        parser.error("test count must be 1–10,000 and repeats must be positive")
    if platform.system() != "Linux" or not platform.machine().startswith("armv7"):
        parser.error("run this benchmark on 32-bit Arm Linux with NEON")
    # The caller prepares the first half while one optional worker prepares
    # the second. Reuse the worker across fits.
    with TemporaryDirectory(prefix="mnist-knn5-build-") as build_dir, ThreadPoolExecutor(max_workers=1) as worker:
        pool = worker if args.prepare_norms and args.fit_workers == 2 else None
        functions, prepared = load_functions(build_dir)
        verify_against_numpy(functions, prepared, pool, check_predictions=not args.fit_only)
        benchmark(functions, prepared, args.dataset, 0 if args.fit_only else args.test_count,
                  args.repeats, args.fit_repeats, pool, args.prepare_norms)


if __name__ == "__main__":
    main()
