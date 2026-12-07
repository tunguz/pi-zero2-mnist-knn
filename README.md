# MNIST kNN on the Raspberry Pi Zero 2 W

Exact 5-nearest-neighbor classification on a Pi Zero 2 W running 32-bit Raspberry Pi OS. The A32 NEON implementations keep the 60,000 training images in RAM. One stores pixels as `uint8`, with optional squared-norm preparation. The other uses `float32` and searches in training blocks with direct squared differences. Both use uniform voting and break ties by lower training index or lower digit label.

On the full 10,000-image test set, every assembly implementation matched all scikit-learn predictions and scored **96.88%**. The best full-set time was **114.68 s** for `uint8` assembly, compared with **541.83 s** for scikit-learn's `float32` baseline. The same-dtype `float32` result was **463.14 s**. See the [inference report](reports/inference.md) for batch sizes, accuracy checks, and worker configuration.

## Source and reports

| Item | Location |
|---|---|
| `uint8` fit, optional norm preparation, and inference | [knn5_mnist_neon.S](knn5_mnist_neon.S) |
| `float32` fit and blocked inference | [knn5_mnist_fit_f32_neon.S](knn5_mnist_fit_f32_neon.S) |
| C reference built with GCC optimization | [knn5_mnist_reference.c](knn5_mnist_reference.c) |
| Benchmark entry points and assembly loop experiments | [benchmarks](benchmarks) |
| Pi benchmark reports and full-set measurement data | [reports](reports/README.md) |

## Reproduce on the Pi

The original environment used an Arm Cortex-A53, 32-bit Raspberry Pi OS, GCC 10.2.1, Python 3.9.2, NumPy 2.0.2, SciPy 1.13.1, and scikit-learn 1.6.1. Enable headless operation or check available RAM before the full `float32` runs. The assembly benchmarks compile their shared libraries in temporary directories.

The commands expect an MNIST archive with `Xtr`, `ytr`, `Xte`, and `yte` arrays. Image rows contain 784 contiguous `uint8` pixels. Labels are stored as little-endian `int64` in the archive. The original benchmark archive matched the canonical Keras split image-for-image and label-for-label. The dataset is available from [Keras](https://keras.io/api/datasets/mnist/) under its documented [CC BY-SA 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/).

To prepare an archive in the expected layout, run from the repository root:

```sh
mkdir -p ~/datasets/mnist
curl -fL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz \
  -o /tmp/keras-mnist.npz
python3 benchmarks/prepare_mnist.py /tmp/keras-mnist.npz ~/datasets/mnist/mnist.npz
```

Run on the Pi from the repository root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dataset=~/datasets/mnist/mnist.npz

python3 benchmark_knn5_mnist.py "$dataset" --fit-only
python3 benchmark_knn5_mnist.py "$dataset" --fit-only --prepare-norms --fit-workers 2
python3 benchmark_knn5_mnist_fit_f32.py "$dataset" --workers 2
python3 benchmarks/compare_pi_assembly_sklearn_fit.py "$dataset" --assembly-workers 1
python3 benchmarks/benchmark_pi_norm_modes.py "$dataset"
python3 benchmark_knn5_mnist_inference.py "$dataset" --test-count 64
```

The complete inference suite times the first 1, 16, and 128 test images on one pinned core. It then runs all 10,000 test images with four pinned workers. It checkpoints completed cases in the run directory, so rerunning the same command resumes an interrupted run. Use a fresh directory for a new measurement.

```sh
python3 benchmarks/benchmark_mnist_inference_sizes.py \
  .benchmark-runs/mnist-full --dataset "$dataset"
```

The archive also includes the [Iris smoke test](benchmarks/sklearn_iris_smoke.py), [scikit-learn in-RAM baseline](benchmarks/sklearn_fit_ram.py), [disk-backed baseline](benchmarks/benchmark_pi_mnist_knn.py), and [norm-loop tuning probes](benchmarks/norm-probes).
