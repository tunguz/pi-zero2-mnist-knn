import argparse
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn import __version__, config_context
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_info


def validate_dataset(archive):
    shapes = {"Xtr": (60000, 784), "ytr": (60000,), "Xte": (10000, 784), "yte": (10000,)}
    arrays = {name: archive[name] for name in shapes}
    for name, expected_shape in shapes.items():
        array = arrays[name]
        if array.shape != expected_shape:
            raise ValueError(f"{name} shape {array.shape}; expected {expected_shape}")
        if name.startswith("X") and array.dtype != np.uint8:
            raise ValueError(f"{name} expected uint8 pixels, found {array.dtype}")
        if name.startswith("y") and not np.array_equal(np.unique(array), np.arange(10)):
            raise ValueError(f"{name} does not contain all ten digit classes")
    return tuple(arrays[name] for name in shapes)


def benchmark(archive_path, test_count):
    prep_start = perf_counter()
    with np.load(archive_path, allow_pickle=False) as archive:
        train_raw, train_labels, test_raw, test_labels = validate_dataset(archive)

    with TemporaryDirectory(prefix="mnist-knn-") as scratch:
        # Keep the training matrix file-backed so the Pi can reclaim its pages.
        train = np.memmap(Path(scratch) / "train.f32", dtype=np.float32, mode="w+", shape=train_raw.shape)
        for start in range(0, len(train), 2048):
            stop = start + 2048
            np.divide(train_raw[start:stop], np.float32(255), dtype=np.float32, out=train[start:stop])
        train.flush()
        del train_raw
        print(f"Data preparation: {perf_counter() - prep_start:.3f} s")

        print(f"scikit-learn {__version__}; NumPy {np.__version__}; 60,000 train, 10,000 test, 784 pixels")
        print("Thread pools:", [(lib['user_api'], lib['num_threads']) for lib in threadpool_info()])
        fit_times = []
        for _ in range(5):
            model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
            start = perf_counter()
            model.fit(train, train_labels)
            fit_times.append(perf_counter() - start)
        print("Fit times (s):", ", ".join(f"{value:.4f}" for value in fit_times))
        print(f"Median fit: {median(fit_times):.4f} s")

        if not test_count:
            return
        test_raw = test_raw[:test_count]
        test_labels = test_labels[:test_count]
        total_seconds = 0.0
        correct = 0
        with config_context(working_memory=24, pairwise_dist_chunk_size=256):
            for offset in range(0, len(test_raw), 256):
                stop = min(offset + 256, len(test_raw))
                batch = test_raw[offset:stop].astype(np.float32)
                batch /= np.float32(255)
                start = perf_counter()
                predictions = model.predict(batch)
                total_seconds += perf_counter() - start
                correct += np.count_nonzero(predictions == test_labels[offset:stop])
                if offset == 0 or stop % 1024 == 0 or stop == len(test_raw):
                    print(f"Predicted {stop}/{len(test_raw)}; predict time {total_seconds:.2f} s")

        print(f"Accuracy: {correct}/{len(test_raw)} ({correct / len(test_raw):.2%})")
        print(f"Prediction: {total_seconds:.3f} s ({len(test_raw) / total_seconds:.1f} images/s)")
        print(f"Peak RSS: {getrusage(RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark scikit-learn with a disk-backed float32 array.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--test-count", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.test_count <= 10_000:
        parser.error("test count must be 0–10,000")
    benchmark(args.dataset, args.test_count)
