import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from functools import partial
import gc
import json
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


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_knn5_mnist as u8
import benchmark_knn5_mnist_fit_f32 as f32
from benchmark_knn5_mnist_inference import float_inference_functions, float_predict


CPU_ORDER = (2, 3, 1, 0)
SIZES = (1, 16, 128, 10_000)
BLOCK = 64
UINT8 = ("Assembly uint8, no norms", "Assembly uint8, prepared norms")
FLOAT32 = ("Assembly float32", "Scikit-learn float32")


def check_swap():
    swap = f32.proc_kib("/proc/self/status", "VmSwap")
    if swap:
        raise RuntimeError(f"Process used {swap} KiB of swap")


def save_results(path, results):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(path)


def call_uint8(native_predict, model, queries):
    output = np.empty(len(queries), dtype=np.uint8)
    if native_predict(ct.byref(model), queries, len(queries), output):
        raise RuntimeError("Uint8 assembly predict failed")
    return output


def time_small(predict, queries, count):
    times = []
    output = None
    for _ in range(3):
        start = perf_counter()
        prediction = predict(queries[:count])
        times.append(perf_counter() - start)
        if output is not None:
            np.testing.assert_array_equal(prediction, output)
        output = prediction
    return times, output


def time_full(name, predict, queries, pools):
    output = np.empty(len(queries), dtype=np.uint8)
    last_report = perf_counter()
    start = last_report
    stride = BLOCK * len(CPU_ORDER)
    for first in range(0, len(queries), stride):
        parts = [slice(begin, min(begin + BLOCK, len(queries)))
                 for begin in range(first, min(first + stride, len(queries)), BLOCK)]
        jobs = [(part, pool.submit(predict, queries[part])) for part, pool in zip(parts[1:], pools)]
        try:
            output[parts[0]] = predict(queries[parts[0]])
        finally:
            for part, job in jobs:
                output[part] = job.result()
        now = perf_counter()
        done = parts[-1].stop
        if first == 0 or now - last_report >= 55 or done == len(queries):
            print(f"Progress {name}: {done}/{len(queries)} images in {now - start:.1f} s", flush=True)
            last_report = now
            check_swap()
    return [perf_counter() - start], output


def run_modes(predictors, queries, truth, sizes, pools, results_path, results):
    for count in sizes:
        for name, predictor in predictors.items():
            records = results.setdefault(name, {})
            if str(count) in records:
                print(f"Previously completed: {name}, {count} images", flush=True)
                continue
            print(f"Starting {name}, {count} images", flush=True)
            if count == len(truth):
                times, output = time_full(name, predictor, queries, pools)
            else:
                predictor(queries[:1])
                times, output = time_small(predictor, queries, count)
            check_swap()
            assert output.shape == (count,) and np.all((0 <= output) & (output <= 9))
            correct = int(np.count_nonzero(output == truth[:count]))
            records[str(count)] = {
                "correct": correct,
                "seconds": times,
                "predictions": output.astype(int).tolist(),
            }
            save_results(results_path, results)
            print(f"Completed {name}, {count}: {median(times):.4f} s, {correct}/{count} correct", flush=True)


def benchmark_uint8(dataset, queries, truth, sizes, pools, output, results):
    if all(str(n) in results.get(name, {}) for name in UINT8 for n in sizes):
        return
    with TemporaryDirectory(prefix="knn5-mnist-u8-sizes-") as scratch:
        _, (fit, _, predict, _) = u8.load_functions(scratch)
        with np.load(dataset, allow_pickle=False) as archive:
            train = archive["Xtr"]
            labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
        assert train.shape == (60_000, 784) and train.dtype == np.uint8
        assert train.flags.owndata and train.flags.c_contiguous and labels.shape == (60_000,)
        _, raw, _ = u8.fit_model(fit, train, labels, prepare_norms=False)
        _, prepared, norms = u8.fit_model(fit, train, labels)
        predictors = dict(zip(UINT8, (partial(call_uint8, predict, raw), partial(call_uint8, predict, prepared))))
        run_modes(predictors, queries, truth, sizes, pools, output, results)
        assert raw.images == prepared.images == train.ctypes.data and prepared.norms == norms.ctypes.data


def benchmark_float32(dataset, queries, truth, sizes, pools, output, results):
    if all(str(n) in results.get(name, {}) for name in FLOAT32 for n in sizes):
        return
    gc.collect()
    ct.CDLL(None).malloc_trim(0)
    with TemporaryDirectory(prefix="knn5-mnist-f32-sizes-") as scratch:
        expand, fit = f32.load_functions(scratch)
        _, predict = float_inference_functions(scratch, f32.FittedModel)
        images, labels = f32.load_data(dataset, expand)
        norms = (ct.c_float * f32.ROWS)()
        model = f32.fit_block(fit, images, labels, norms, 0, f32.ROWS)
        train = np.ctypeslib.as_array(images).reshape(f32.ROWS, 784)
        query = np.divide(queries, np.float32(255), dtype=np.float32)
        baseline = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        baseline.fit(train, np.ctypeslib.as_array(labels))
        assert np.shares_memory(train, baseline._fit_X)
        assert ArgKmin.is_usable_for(query[:1], train, "euclidean")

        def predict_sklearn(batch):
            # Scikit-learn's configuration is local to each worker thread.
            with sklearn.config_context(working_memory=24, pairwise_dist_chunk_size=128):
                return baseline.predict(batch)

        predictors = dict(zip(FLOAT32, (partial(float_predict, predict, model), predict_sklearn)))
        run_modes(predictors, query, truth, sizes, pools, output, results)


def compare_all(results, sizes):
    for size in sizes:
        raw = results[UINT8[0]][str(size)]["predictions"]
        prepared = results[UINT8[1]][str(size)]["predictions"]
        if raw != prepared:
            raise RuntimeError(f"Uint8 assembly paths disagreed on {size} images")
        sklearn_predictions = np.asarray(results[FLOAT32[1]][str(size)]["predictions"])
        for name in UINT8 + FLOAT32[:1]:
            ours = np.asarray(results[name][str(size)]["predictions"])
            agreement = int(np.count_nonzero(ours == sklearn_predictions))
            print(f"Agreement {name} vs scikit-learn, {size}: {agreement}/{size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Benchmark successive inference batch sizes.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    args = parser.parse_args()
    dataset = args.dataset
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "results.json"
    results = json.loads(output.read_text()) if output.exists() else {}
    assert set(CPU_ORDER) == os.sched_getaffinity(0)
    os.sched_setaffinity(0, {CPU_ORDER[0]})
    with np.load(dataset, allow_pickle=False) as archive:
        queries = archive["Xte"]
        truth = archive["yte"]
    assert queries.shape == (10_000, 784) and queries.dtype == np.uint8 and truth.shape == (10_000,)
    print(f"scikit-learn {sklearn.__version__}. CPU order {CPU_ORDER}. All 60,000 training rows per model.", flush=True)
    with ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, {cpu})))
                 for cpu in CPU_ORDER[1:]]
        assert [pool.submit(os.sched_getaffinity, 0).result() for pool in pools] == [{cpu} for cpu in CPU_ORDER[1:]]
        for sizes in (tuple(size for size in args.sizes if size < 10_000),
                      tuple(size for size in args.sizes if size == 10_000)):
            if sizes:
                benchmark_uint8(dataset, queries, truth, sizes, pools, output, results)
                benchmark_float32(dataset, queries, truth, sizes, pools, output, results)
    compare_all(results, args.sizes)
    print("Complete. Zero swap used by inference process.", flush=True)


if __name__ == "__main__":
    main()
