# Inference on the Pi Zero 2 W

All variants used brute-force Euclidean 5-NN with uniform voting and searched the full 60,000-image training set in RAM. The scikit-learn 1.6.1 baseline used normalized `float32` pixels. The integer assembly paths retained `uint8` pixels and normalized their distances when checking numerical agreement. Every measured time excludes fit and data preparation.

## 64-image numerical check

Three predictions of the first 64 test images were timed per method on pinned CPU 2. Both `uint8` modes used the same training array. Both `float32` implementations used the same normalized array.

| Method | Run times | Median | Correct |
|---|---|---:|---:|
| Assembly `uint8`, no norms | 2.546, 2.533, 2.531 s | 2.533 s | 63/64 |
| Assembly `uint8`, prepared norms | 2.816, 2.817, 2.816 s | 2.816 s | 63/64 |
| Assembly `float32` | 7.059, 7.055, 7.038 s | 7.055 s | 63/64 |
| scikit-learn `float32` | 8.904, 8.319, 8.172 s | 8.319 s | 63/64 |

Every assembly path matched all 64 scikit-learn labels and all 320 ordered nearest-neighbor indices. The maximum absolute differences in normalized Euclidean distance were 3.6130152e-7 for both `uint8` paths and 6.7812346e-7 for `float32` assembly. The process used zero swap. [Reproduction script](../benchmark_knn5_mnist_inference.py)

## Batch sizes and full MNIST test set

The three smaller cases used the first 1, 16, or 128 test images and report medians of three timings on pinned CPU 2. Each full-set row was timed once with four pinned workers, each processing batches of up to 64 images. The process used zero swap.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | scikit-learn `float32` | Correct, all methods |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0399 s | 0.0442 s | 0.1187 s | 1.5064 s | 1/1 |
| 16 | 0.6336 s | 0.7009 s | 1.7701 s | 3.0179 s | 16/16 |
| 128 | 5.0661 s | 5.6044 s | 14.0678 s | 14.7792 s | 126/128 |
| 10,000 | 114.6751 s | 137.2111 s | 463.1361 s | 541.8264 s | 9,688/10,000 |

Each assembly variant matched every scikit-learn label in all four cases. The full-set accuracy was **96.88%**. Raw `uint8` assembly was 4.72× faster than the normalized `float32` baseline on the full set, and `float32` assembly was 1.17× faster with the same dtype. The full comparison measured predicted labels. The numerical distance comparison above covers the 64-image batch.

[Batch benchmark](../benchmarks/benchmark_mnist_inference_sizes.py) · [Raw timings and per-image labels](data/mnist-inference-sizes.json)
