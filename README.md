# MNIST kNN on the Raspberry Pi Zero 2 W

Exact 5-nearest-neighbor classification on a Pi Zero 2 W running 32-bit Raspberry Pi OS. The A32 NEON implementations keep the 60,000 training images in RAM. One stores pixels as `uint8`, with optional squared-norm preparation. The other uses `float32` and searches in training blocks with direct squared differences. Both use uniform voting and break ties by lower training index or lower digit label.

## Full MNIST int8 neural network

The 784 → 64 → 10 network was trained on all 60,000 MNIST training images. Both builds used the same exported weights and all 10,000 test images. The packed ARMv7 NEON widening multiply kernel computes four output neurons together, sharing input loads.

| Pinned cores | Original (s) | Packed (s) | Speedup | Accuracy in both builds |
|---:|---:|---:|---:|---:|
| 1 | 0.5274 | 0.2668 | 1.98× | 9,757/10,000 (97.57%) |
| 2 | 0.2669 | 0.1368 | 1.95× | 9,757/10,000 (97.57%) |
| 3 | 0.1805 | 0.0930 | 1.94× | 9,757/10,000 (97.57%) |
| 4 | 0.1360 | 0.0706 | 1.93× | 9,757/10,000 (97.57%) |

Times are medians of three full passes in 128-image batches. Each original and packed pair ran in the same session. Every prediction and all 100,000 integer class scores matched the NumPy reference on every pass.

[Source and reproduction commands](benchmarks/int8-network/README.md) · [Raw results](benchmarks/int8-network/results) · [Comparison across all three boards](https://github.com/tunguz/pico2-mnist-benchmarks#full-10000-image-int8-comparison)

## Optimized Pi 5 vs. Pi Zero 2 W benchmarks

Both optimized builds ran exact Euclidean 5-NN on the same 60,000 MNIST training images in RAM. The timings compare each board with its native assembly build and operating environment. Cross-board speedups divide the Pi Zero 2 W time by the Pi 5 time. Speedups vs. scikit-learn divide the scikit-learn time by the method time on the same board. The optimized assembly and scikit-learn 1.6.1 benchmarks on both boards were refreshed on December 8, 2026, using the same dataset, CPU pinning, and inference batch sizes.

### Optimized fit on one pinned core

Median milliseconds across nine timed fits after warm-up on CPU 2. Input arrays were already loaded. Eager fits include squared-norm preparation. Each assembly fit is compared with scikit-learn using the same input dtype.

| Fit path | Pi 5 (ms) | Pi Zero 2 W (ms) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
|---|---:|---:|---:|---:|---:|
| Assembly `uint8`, no norms | 0.079 | 0.333 | 4.22× | 73.41× | 75.98× |
| Assembly `uint8`, eager norms | 4.421 | 27.129 | 6.14× | 1.31× | 0.93× |
| scikit-learn `uint8` | 5.799 | 25.303 | 4.36× | 1.00× | 1.00× |
| Assembly `float32`, eager norms | 13.917 | 85.398 | 6.14× | 1.57× | 1.94× |
| scikit-learn `float32` | 21.826 | 165.875 | 7.60× | 1.00× | 1.00× |

The Pi Zero 2 W’s eager `uint8` assembly fit took about 7% longer than scikit-learn’s `uint8` fit.

### Optimized inference by test batch size

Times are in seconds and exclude fit, loading, and normalization. The 1-, 16-, and 128-image results are medians of three runs on CPU 2. The full test set was timed once per method with four pinned workers. All inference speedups vs. scikit-learn use its normalized `float32` baseline. Inference speedups are calculated from unrounded timings.

| Test images | Inference path | Pi 5 (s) | Pi Zero 2 W (s) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Assembly `uint8`, no norms | 0.0018 | 0.0320 | 18.01× | 53.92× | 47.08× |
| 1 | Assembly `uint8`, prepared norms | 0.0017 | 0.0295 | 17.04× | 55.32× | 51.08× |
| 1 | Assembly `float32` | 0.0066 | 0.0643 | 9.68× | 14.45× | 23.47× |
| 1 | scikit-learn `float32` | 0.0959 | 1.5082 | 15.73× | 1.00× | 1.00× |
| 16 | Assembly `uint8`, no norms | 0.0123 | 0.2739 | 22.27× | 15.12× | 11.12× |
| 16 | Assembly `uint8`, prepared norms | 0.0125 | 0.2725 | 21.88× | 14.94× | 11.18× |
| 16 | Assembly `float32` | 0.0657 | 1.0985 | 16.72× | 2.83× | 2.77× |
| 16 | scikit-learn `float32` | 0.1860 | 3.0470 | 16.38× | 1.00× | 1.00× |
| 128 | Assembly `uint8`, no norms | 0.0768 | 2.0195 | 26.28× | 11.87× | 7.38× |
| 128 | Assembly `uint8`, prepared norms | 0.0776 | 2.0060 | 25.86× | 11.75× | 7.43× |
| 128 | Assembly `float32` | 0.4234 | 5.4771 | 12.94× | 2.15× | 2.72× |
| 128 | scikit-learn `float32` | 0.9119 | 14.9065 | 16.35× | 1.00× | 1.00× |
| 10,000 | Assembly `uint8`, no norms | 1.7787 | 41.3372 | 23.24× | 41.51× | 10.65× |
| 10,000 | Assembly `uint8`, prepared norms | 1.8090 | 41.1381 | 22.74× | 40.82× | 10.70× |
| 10,000 | Assembly `float32` | 10.8299 | 191.5952 | 17.69× | 6.82× | 2.30× |
| 10,000 | scikit-learn `float32` | 73.8353 | 440.2905 | 5.96× | 1.00× | 1.00× |

The three assembly methods and scikit-learn produced identical labels across both boards and correctly classified **9,688 of 10,000 images (96.88%)**.

[Pi 5 refreshed raw results](https://github.com/tunguz/pi-5-mnist-knn/tree/main/reports/data/pi5-refresh) · [Pi 5 optimization report](https://github.com/tunguz/pi-5-mnist-knn/blob/48f49f03b4a9c86f3f24d7d4155d8527c762759b/reports/optimization.md) · [Pi Zero 2 W optimization report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/6c1be5d619e53eef8a200b394c0a92b1f0a8ff33/reports/zero2-optimization.md) · [Pi Zero 2 W refreshed assembly raw results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/zero2-assembly-refresh) · [Pi Zero 2 W refreshed scikit-learn raw results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/zero2-sklearn-refresh)

## Full MNIST inference scaling

Each run predicted all 10,000 test images against 60,000 in-memory training images. Workers were pinned in the order **2, 3, 1, 0**, with 64 queries per worker per batch and one BLAS and OpenMP thread per worker. The 1-, 2-, and 3-worker columns are new measurements. The 4-worker column uses the previously measured full-set run on each board with the same batch size and pinning.

Times are in seconds. Parentheses show speedup relative to one worker for the same method on the same board. Fit, loading, normalization, and checkpoint writes are outside the timed inference.

After an out-of-memory interruption on the Pi Zero 2 W, the two-worker scikit-learn run completed in a fresh process.

| Board | Inference path | 1 worker (s) | 2 workers (s, speedup) | 3 workers (s, speedup) | 4 workers (s, speedup) |
|---|---|---:|---:|---:|---:|
| Pi 5 | Assembly `uint8`, no norms | 5.99 | 3.00 (2.00×) | 2.06 (2.91×) | 1.78 (3.37×) |
| Pi 5 | Assembly `uint8`, prepared norms | 6.06 | 3.03 (2.00×) | 2.08 (2.91×) | 1.81 (3.35×) |
| Pi 5 | Assembly `float32` | 33.40 | 16.81 (1.99×) | 11.79 (2.83×) | 10.83 (3.08×) |
| Pi 5 | scikit-learn `float32` | 76.81 | 41.82 (1.84×) | 53.40 (1.44×) | 73.84 (1.04×) |
| Pi Zero 2 W | Assembly `uint8`, no norms | 157.30 | 79.43 (1.98×) | 53.50 (2.94×) | 41.34 (3.81×) |
| Pi Zero 2 W | Assembly `uint8`, prepared norms | 156.28 | 78.85 (1.98×) | 53.10 (2.94×) | 41.14 (3.80×) |
| Pi Zero 2 W | Assembly `float32` | 453.50 | 247.05 (1.84×) | 163.62 (2.77×) | 191.60 (2.37×) |
| Pi Zero 2 W | scikit-learn `float32` | 1423.89 | 827.77 (1.72×) | 494.75 (2.88×) | 440.29 (3.23×) |

Predictions matched across all worker counts, methods, and boards, with **9,688 of 10,000 images correct (96.88%)**.

[Pi 5 scaling measurements](https://github.com/tunguz/pi-5-mnist-knn/tree/main/reports/data/inference-scaling) · [Pi Zero 2 W scaling measurements](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/inference-scaling) · [Pi 5 four-worker results](https://github.com/tunguz/pi-5-mnist-knn/tree/fa58f82b9d1bcfc64b3b1469f95865e083101af8/reports/data/pi5-refresh) · [Pi Zero 2 W four-worker assembly results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-assembly-refresh) · [Pi Zero 2 W four-worker scikit-learn results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-sklearn-refresh)

## ARM32 optimization benchmarks

The original and optimized kernels ran on the same Pi Zero 2 W with all 60,000 training images in RAM. The optimized kernels matched all original predictions and scored **96.88%** on the full test set.

### Inference before and after optimization

Cells show original → optimized seconds, with the speedup in parentheses. The 1-, 16-, and 128-image results are medians of three paired runs on one pinned core. The 10,000-image comparison uses the earlier original results and a new optimized run, each timed once per method on four pinned workers.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | Correct, all methods |
|---:|---:|---:|---:|---:|
| 1 | 0.0401 → 0.0296 (1.36×) | 0.0442 → 0.0296 (1.49×) | 0.1167 → 0.0595 (1.96×) | 1/1 |
| 16 | 0.6333 → 0.2735 (2.32×) | 0.7010 → 0.2720 (2.58×) | 1.7682 → 0.7225 (2.45×) | 16/16 |
| 128 | 5.0664 → 2.0175 (2.51×) | 5.6074 → 2.0039 (2.80×) | 14.0553 → 5.3979 (2.60×) | 126/128 |
| 10,000 | 114.6751 → 40.8128 (2.81×) | 137.2111 → 40.4824 (3.39×) | 463.1361 → 161.9440 (2.86×) | 9,688/10,000 |

### Fit before and after optimization

Median milliseconds from nine timed fits per implementation on one pinned core, with input arrays already loaded. The norm buffers matched exactly.

| Fit path | Original (ms) | Optimized (ms) | Speedup |
|---|---:|---:|---:|
| Assembly `uint8`, no norms | 0.187 | 0.179 | 1.04× |
| Assembly `uint8`, eager norms | 27.118 | 27.102 | 1.00× |
| Assembly `float32`, eager norms | 85.536 | 85.290 | 1.00× |

[Optimization report and methodology](reports/zero2-optimization.md) · [Raw timings and predictions](reports/data/zero2-optimization)

## Inference by test batch size

On the full 10,000-image test set, every assembly implementation matched all scikit-learn predictions and scored **96.88%**. The best full-set time was **114.68 s** for `uint8` assembly, compared with **541.83 s** for scikit-learn's `float32` baseline. The same-dtype `float32` result was **463.14 s**. These timings are from the original kernels. See the [original inference report](reports/inference.md) for the measurement setup.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | scikit-learn `float32` | Correct, all methods |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0399 s** | 0.0442 s | 0.1187 s | 1.5064 s | 1/1 |
| 16 | **0.6336 s** | 0.7009 s | 1.7701 s | 3.0179 s | 16/16 |
| 128 | **5.0661 s** | 5.6044 s | 14.0678 s | 14.7792 s | 126/128 |
| 10,000 | **114.68 s** | 137.21 s | 463.14 s | 541.83 s | 9,688/10,000 |

The first three rows are medians of three runs on one pinned core. The full test set was timed once per method with four pinned workers. [Inference report](reports/inference.md#batch-sizes-and-full-mnist-test-set)

## Fit and norm preparation

The original fit sweep reports median times in milliseconds for 60,000 training images in RAM. The deferred total includes fit and subsequent norm preparation. Scikit-learn uses `n_jobs` for neighbor search, so its fit timings stay nearly flat.

| Assembly workers / sklearn `n_jobs` | Assembly `uint8` no norms | Assembly `uint8` eager norms | Assembly `uint8` deferred total | sklearn `uint8` | Assembly `float32` eager norms | sklearn `float32` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.27** | 27.09 | 27.27 | 25.18 | 85.47 | 165.76 |
| 2 | 0.74 | **24.37** | **24.35** | 25.18 | **82.88** | 165.78 |
| 3 | 1.04 | 26.06 | 26.15 | 25.18 | 86.10 | 165.66 |
| 4 | 1.45 | 27.69 | 27.48 | 25.13 | 90.18 | 165.75 |

[Multicore fit and norm-preparation report](reports/multicore-fit.md#final-norm-mode-matrix)

## Source and reports

| Item | Location |
|---|---|
| `uint8` fit, optional norm preparation, and inference | [knn5_mnist_neon.S](knn5_mnist_neon.S) |
| `float32` fit and blocked inference | [knn5_mnist_fit_f32_neon.S](knn5_mnist_fit_f32_neon.S) |
| Two-by-two projection for exact batch pruning | [knn5_mnist_project.c](knn5_mnist_project.c) |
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
