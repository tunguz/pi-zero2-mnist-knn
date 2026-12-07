"""Compare uint8 NEON norm-loop variants with the same resident training data."""

import argparse
import ctypes as ct
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


class Model(ct.Structure):
    _fields_ = [("train", ct.c_void_p), ("labels", ct.c_void_p),
                ("norms", ct.c_void_p), ("count", ct.c_uint32)]


def load_fits(directory, build_dir, address):
    functions = {}
    for source in sorted(directory.glob("*.S")):
        if (source.stem == "align128" and address % 16
                or source.stem == "loadmultiple" and address % 4):
            print(f"Skipped {source.name} because the training buffer does not meet its alignment requirement.")
            continue
        binary = Path(build_dir) / source.with_suffix(".so").name
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-marm", "-mcpu=cortex-a53", "-mfpu=neon",
             str(source), "-o", str(binary)],
            check=True,
        )
        fit = ct.CDLL(str(binary)).knn5_mnist_fit
        fit.argtypes = [ct.POINTER(Model), ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
        fit.restype = ct.c_int
        functions[source.stem] = fit
    return functions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("variants", choices=("initial", "prefetch"))
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("at least two runs are required including warm-up")

    os.sched_setaffinity(0, {2})
    with np.load(args.dataset, allow_pickle=False) as archive:
        train = archive["Xtr"]
        labels = np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
    assert train.shape == (60_000, 784) and train.dtype == np.uint8 and train.flags.c_contiguous
    assert labels.shape == (len(train),)

    variants = Path(__file__).resolve().parent / args.variants
    with TemporaryDirectory(prefix="mnist-knn5-loop-probes-") as build_dir:
        functions = load_fits(variants, build_dir, train.ctypes.data)
        results = {name: [] for name in functions}
        norms = np.empty(len(train), dtype=np.uint32)
        names = list(functions)
        reference = None
        for run in range(args.runs):
            offset = run % len(names)
            for name in names[offset:] + names[:offset]:
                model = Model()
                start = perf_counter()
                status = functions[name](ct.byref(model), train.ctypes.data, labels.ctypes.data,
                                         len(train), norms.ctypes.data)
                elapsed = perf_counter() - start
                assert status == 0
                if reference is None:
                    reference = norms.copy()
                else:
                    np.testing.assert_array_equal(norms, reference)
                if run:
                    results[name].append(elapsed * 1000)

    for name, runs in results.items():
        print(f"{name}: median {median(runs):.3f} ms, range {min(runs):.3f}–{max(runs):.3f} ms")


if __name__ == "__main__":
    main()
