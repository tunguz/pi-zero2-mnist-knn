"""Convert the checksum-verified Keras MNIST archive to the benchmark layout."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


KERAS_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists() or args.destination.is_symlink():
        parser.error("destination already exists")
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != KERAS_SHA256:
        parser.error("source checksum does not match the canonical Keras MNIST archive")

    with np.load(args.source, allow_pickle=False) as source:
        arrays = {
            "Xtr": source["x_train"].reshape(60_000, 784),
            "ytr": source["y_train"].astype("<i8"),
            "Xte": source["x_test"].reshape(10_000, 784),
            "yte": source["y_test"].astype("<i8"),
        }
    if arrays["Xtr"].dtype != np.uint8 or arrays["Xte"].dtype != np.uint8:
        raise ValueError("Expected uint8 image data")

    with NamedTemporaryFile(dir=args.destination.parent, prefix=".mnist-") as output:
        np.savez(output, **arrays)
        output.flush()
        os.link(output.name, args.destination)


if __name__ == "__main__":
    main()
