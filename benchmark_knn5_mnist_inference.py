"""Compare assembly 5-NN inference with scikit-learn on a 32-bit Pi.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and give the path to
mnist.npz. The assembly sources and their fit scripts can be beside this
file or installed in knn5-neon and knn5-f32-neon beside the dataset.
"""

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
from sklearn.metrics._pairwise_distances_reduction import ArgKmin
from sklearn.neighbors import KNeighborsClassifier


K = 5
PIXELS = 784
FLOAT_ARRAY = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
BYTE_ARRAY = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
INDEX_ARRAY = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")


def float_inference_functions(build_dir, model_type):
    library = ct.CDLL(str(Path(build_dir) / "fit_f32.so"))
    search = library.knn5_mnist_neighbors_f32
    search.argtypes = [ct.POINTER(model_type), FLOAT_ARRAY, ct.c_uint32, INDEX_ARRAY, FLOAT_ARRAY]
    search.restype = ct.c_int
    predict = library.knn5_mnist_predict_f32
    predict.argtypes = [ct.POINTER(model_type), FLOAT_ARRAY, ct.c_uint32, BYTE_ARRAY]
    predict.restype = ct.c_int
    return search, predict


def float_neighbors(search, model, queries):
    indices = np.empty((len(queries), K), dtype=np.uint32)
    squared = np.empty((len(queries), K), dtype=np.float32)
    if search(ct.byref(model), queries, len(queries), indices, squared):
        raise RuntimeError("Float32 assembly neighbor search failed")
    return indices, squared


def float_predict(predict, model, queries):
    output = np.empty(len(queries), dtype=np.uint8)
    if predict(ct.byref(model), queries, len(queries), output):
        raise RuntimeError("Float32 assembly prediction failed")
    return output


def verify_float_fixtures(f32, fit, search, predict):
    rng = np.random.default_rng(219)
    train = rng.integers(-4, 5, size=(257, PIXELS), dtype=np.int16).astype(np.float32)
    train += np.float32(16384)
    queries = train[np.resize([0, 128, 256], 65)].copy()
    labels = (np.arange(len(train)) % 10).astype(np.uint8)
    norms = (ct.c_float * len(train))()
    model = f32.fit_block(fit, np.ctypeslib.as_ctypes(train), np.ctypeslib.as_ctypes(labels), norms, 0, len(train))
    indices, squared = float_neighbors(search, model, queries)
    numeric = train.astype(np.float64)
    expected_votes = []
    for index in (0, 1, 2, 63, 64):
        delta = numeric - queries[index].astype(np.float64)
        distance = (delta * delta).sum(axis=1)
        nearest = np.argsort(distance, kind="stable")[:K]
        np.testing.assert_array_equal(indices[index], nearest)
        np.testing.assert_array_equal(squared[index], distance[nearest])
        expected_votes.append(np.argmax(np.bincount(labels[nearest], minlength=10)))
    np.testing.assert_array_equal(float_predict(predict, model, queries)[[0, 1, 2, 63, 64]], expected_votes)
    invalid = queries[:1].copy()
    invalid[0, 0] = np.nan
    assert search(ct.byref(model), invalid, 1, indices[:1], squared[:1]) == -1
    print("Float32 checks passed: exact fixture distances, offset data, block tails, and invalid queries.", flush=True)


def timed_predictors(predictors, repeats, expected):
    names = list(predictors)
    timings = {name: [] for name in names}
    predictions = {}
    for run in range(repeats):
        order = names if run % 2 == 0 else list(reversed(names))
        for name in order:
            start = perf_counter()
            output = predictors[name]()
            elapsed = perf_counter() - start
            if name in predictions:
                np.testing.assert_array_equal(output, predictions[name])
            predictions[name] = output
            timings[name].append(elapsed)
            print(f"{name}, run {run + 1}: {elapsed:.3f} s", flush=True)
    for name in names:
        correct = np.count_nonzero(predictions[name] == expected)
        print(f"{name}: median {median(timings[name]):.3f} s; accuracy {correct}/{len(expected)}", flush=True)
    return predictions, timings


def uint8_inference(u8, dataset, build_dir, query_count, repeats):
    _, (fit, search, predict, _) = u8.load_functions(build_dir)
    with np.load(dataset, allow_pickle=False) as archive:
        train = archive["Xtr"]
        labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
        queries = np.ascontiguousarray(archive["Xte"][:query_count])
        expected = archive["yte"][:query_count]
    assert train.dtype == queries.dtype == np.uint8 and train.shape == (60_000, PIXELS)
    assert queries.shape == (query_count, PIXELS) and labels.shape == (len(train),)
    _, raw_model, _ = u8.fit_model(fit, train, labels, prepare_norms=False)
    _, prepared_model, norms = u8.fit_model(fit, train, labels)

    def predict_uint8(model):
        result = np.empty(len(queries), dtype=np.uint8)
        if predict(ct.byref(model), queries, len(queries), result):
            raise RuntimeError("Uint8 assembly prediction failed")
        return result

    predictors = {
        "Assembly uint8, no norms": lambda: predict_uint8(raw_model),
        "Assembly uint8, prepared norms": lambda: predict_uint8(prepared_model),
    }
    predictions, timings = timed_predictors(predictors, repeats, expected)
    raw_neighbors = [u8.neighbors(lambda q, i, d: search(ct.byref(raw_model), q, i, d), query)
                     for query in queries]
    prepared_neighbors = [u8.neighbors(lambda q, i, d: search(ct.byref(prepared_model), q, i, d), query)
                          for query in queries]
    for raw, prepared in zip(raw_neighbors, prepared_neighbors):
        np.testing.assert_array_equal(raw[0], prepared[0])
        np.testing.assert_array_equal(raw[1], prepared[1])
    np.testing.assert_array_equal(*predictions.values())
    assert prepared_model.norms == norms.ctypes.data
    indices, squared = (np.stack(values) for values in zip(*prepared_neighbors))
    distances = np.sqrt(squared.astype(np.float64)) / 255.0
    return predictions, timings, indices, distances, queries, expected


def compare_to_sklearn(name, labels, indices, distances, reference_labels, reference_indices, reference_distances):
    agreements = np.count_nonzero(labels == reference_labels)
    ordered = np.count_nonzero(np.all(indices == reference_indices, axis=1))
    overlap = sum(len(set(left) & set(right)) for left, right in zip(indices, reference_indices))
    difference = np.abs(distances - reference_distances)
    print(f"{name} vs scikit-learn: {agreements}/{len(labels)} labels, {ordered}/{len(labels)} ordered top-five lists, "
          f"{overlap}/{indices.size} neighbors in common, maximum distance error {difference.max():.8g}", flush=True)
    np.testing.assert_allclose(distances, reference_distances, rtol=3e-6, atol=3e-6)
    if agreements / len(labels) < 0.98 or overlap / indices.size < 0.98:
        raise AssertionError(f"{name} neighbor or classification agreement is below 98%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--test-count", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.test_count <= 10_000 or args.repeats < 1:
        parser.error("test count must be 1–10,000 and repeats must be positive")
    source = Path(__file__).resolve().parent
    root = args.dataset.resolve().parent
    sys.path[:0] = [str(source), str(root / "knn5-neon"), str(root / "knn5-f32-neon")]
    import benchmark_knn5_mnist as u8
    import benchmark_knn5_mnist_fit_f32 as f32

    os.sched_setaffinity(0, {2})
    print(f"CPU 2, scikit-learn {sklearn.__version__}, 60,000 training images, first {args.test_count} test images.", flush=True)
    with TemporaryDirectory(prefix="knn5-u8-infer-") as u8_dir, TemporaryDirectory(prefix="knn5-f32-infer-") as f32_dir:
        expand, fit = f32.load_functions(f32_dir)
        search, predict = float_inference_functions(f32_dir, f32.FittedModel)
        verify_float_fixtures(f32, fit, search, predict)
        u8_predictions, u8_times, u8_indices, u8_distances, queries, expected = uint8_inference(
            u8, args.dataset, u8_dir, args.test_count, args.repeats,
        )

        gc.collect()
        ct.CDLL(None).malloc_trim(0)
        images, labels = f32.load_data(args.dataset, expand)
        norms = (ct.c_float * f32.ROWS)()
        assembly_model = f32.fit_block(fit, images, labels, norms, 0, f32.ROWS)
        train = np.ctypeslib.as_array(images).reshape(f32.ROWS, PIXELS)
        query = np.divide(queries, np.float32(255), dtype=np.float32)
        baseline = KNeighborsClassifier(n_neighbors=K, algorithm="brute", metric="euclidean", n_jobs=1)
        baseline.fit(train, np.ctypeslib.as_array(labels))
        assert np.shares_memory(train, baseline._fit_X)
        predictors = {
            "Assembly float32": lambda: float_predict(predict, assembly_model, query),
            "Scikit-learn float32": lambda: baseline.predict(query),
        }
        with sklearn.config_context(working_memory=24, pairwise_dist_chunk_size=128):
            if not ArgKmin.is_usable_for(query, train, "euclidean"):
                raise RuntimeError("Expected scikit-learn's memory-bounded float32 reduction")
            predictions, timings = timed_predictors(predictors, args.repeats, expected)
            reference_distances, reference_indices = baseline.kneighbors(query)
        f32_indices, f32_squared = float_neighbors(search, assembly_model, query)

        reference_labels = predictions["Scikit-learn float32"]
        reference_time = median(timings["Scikit-learn float32"])
        for name, predicted in u8_predictions.items():
            compare_to_sklearn(name, predicted, u8_indices, u8_distances, reference_labels, reference_indices, reference_distances)
            print(f"{name}: scikit-learn time / assembly time = {reference_time / median(u8_times[name]):.3f}x")
        compare_to_sklearn("Assembly float32", predictions["Assembly float32"], f32_indices,
                           np.sqrt(f32_squared.astype(np.float64)), reference_labels, reference_indices, reference_distances)
        print(f"Assembly float32: scikit-learn time / assembly time = {reference_time / median(timings['Assembly float32']):.3f}x")
        swap = f32.proc_kib("/proc/self/status", "VmSwap")
        if swap:
            raise RuntimeError(f"Inference benchmark used {swap} KiB of swap")
        print(f"Inference benchmark swap: {swap} KiB.", flush=True)


if __name__ == "__main__":
    main()
