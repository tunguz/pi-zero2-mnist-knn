import argparse
import ctypes
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from zipfile import ZipFile

import numpy as np
from sklearn import __version__
from sklearn.neighbors import KNeighborsClassifier


MIB = 1024**2
TRAIN_SHAPE = (60_000, 784)
TRAIN_BYTES = TRAIN_SHAPE[0] * TRAIN_SHAPE[1] * np.dtype(np.float32).itemsize
RESERVE_BYTES = 16 * MIB


def proc_kib(path, field):
    for line in Path(path).read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"{field} missing from {path}")


def available_bytes():
    return proc_kib("/proc/meminfo", "MemAvailable") * 1024


def check_swap():
    if proc_kib("/proc/self/status", "VmSwap"):
        raise RuntimeError("The benchmark process used swap.")


def read_training_data(archive_path):
    with ZipFile(archive_path) as archive:
        with archive.open("ytr.npy") as source:
            labels = np.lib.format.read_array(source, allow_pickle=False)
        assert labels.shape == (60_000,)
        ctypes.CDLL(None).malloc_trim(0)
        available = available_bytes()
        if available < TRAIN_BYTES + RESERVE_BYTES:
            sleep(3)
            available = available_bytes()
        print(f"scikit-learn {__version__}; available after imports and labels: {available / MIB:.1f} MiB")
        if available < TRAIN_BYTES + RESERVE_BYTES:
            raise RuntimeError("Insufficient RAM for the float32 array and 16 MiB of headroom.")

        start = perf_counter()
        with archive.open("Xtr.npy") as source:
            if np.lib.format.read_magic(source) != (1, 0):
                raise ValueError("Unexpected NPY format version")
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(source)
            assert shape == TRAIN_SHAPE and not fortran_order and dtype == np.uint8
            train = np.empty(shape, dtype=np.float32)
            for offset in range(0, len(train), 512):
                stop = min(offset + 512, len(train))
                if available_bytes() < RESERVE_BYTES:
                    raise RuntimeError("Available RAM dropped below 16 MiB during preparation.")
                raw = np.frombuffer(source.read((stop - offset) * shape[1]), dtype=np.uint8)
                np.divide(raw.reshape(-1, shape[1]), np.float32(255), dtype=np.float32, out=train[offset:stop])
        check_swap()
        print(f"Prepared {len(train):,} float32 images and labels ({(train.nbytes + labels.nbytes) / MIB:.1f} MiB) in {perf_counter() - start:.3f} s")
        return train, labels



def main():
    parser = argparse.ArgumentParser(description="Stream float32 MNIST into RAM and time scikit-learn fits.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    train, labels = read_training_data(args.dataset)
    fit_times = []
    for _ in range(5):
        classifier = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        start = perf_counter()
        classifier.fit(train, labels)
        fit_times.append(perf_counter() - start)
        assert classifier.n_samples_fit_ == 60_000 and classifier._fit_X.dtype == np.float32
        assert np.shares_memory(classifier._fit_X, train)
        check_swap()

    middle = median(fit_times)
    print("Fit runs in seconds:", ", ".join(f"{seconds:.6f}" for seconds in fit_times))
    print(f"Median fit: {middle:.6f} s; range {min(fit_times):.6f} to {max(fit_times):.6f} s")
    print(f"Disk-backed float32 fit was {8.2032 / middle:.1f}x slower; RAM float32 fit was {middle / 0.041290:.2f}x the RAM uint8 fit.")
    print("Training was in ordinary RAM and the benchmark process used no swap.")


if __name__ == "__main__":
    main()
