# Exact kNN optimization on the Raspberry Pi Zero 2 W

The port ran all 10,000 test images in **40.81 s** with `uint8` and no norms, **40.48 s** with prepared `uint8` norms, and **161.94 s** with `float32`. These were **2.81×**, **3.39×**, and **2.86×** the speeds of the original full-set runs. Every benchmarked prediction matched the original assembly.

## What was ported

The board runs 32-bit Raspberry Pi OS on Cortex-A53 cores. The port uses ARM32 NEON widening multiplication and pairwise accumulation for integer distances. Small batches use partial squared-distance bounds over the middle of each training row. Larger `uint8` batches use the Pi 5’s 2×2 mean projection as a lower bound, with NEON intrinsics for the projection and handwritten ARM32 for exact candidate distances. The `float32` kernel widens the checked range before it computes the complete distance in the original FMA summation order. Both fits use a vectorized label check.

## Inference

All cases used the same 60,000 MNIST training images in RAM. Each cell shows original → optimized seconds, with speedup in parentheses. The 1-, 16-, and 128-image results are three paired runs of each implementation on CPU 2. The full-set optimized results are single runs with four pinned workers and use the original recorded full-set timings from the same board as the baseline. Projection construction is included in prediction time.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | Correct, all methods |
|---:|---:|---:|---:|---:|
| 1 | 0.0401 → 0.0296 (1.36×) | 0.0442 → 0.0296 (1.49×) | 0.1167 → 0.0595 (1.96×) | 1/1 |
| 16 | 0.6333 → 0.2735 (2.32×) | 0.7010 → 0.2720 (2.58×) | 1.7682 → 0.7225 (2.45×) | 16/16 |
| 128 | 5.0664 → 2.0175 (2.51×) | 5.6074 → 2.0039 (2.80×) | 14.0553 → 5.3979 (2.60×) | 126/128 |
| 10,000 | 114.6751 → 40.8128 (2.81×) | 137.2111 → 40.4824 (3.39×) | 463.1361 → 161.9440 (2.86×) | 9,688/10,000 |

The full-set accuracy was **96.88%**. A separate 64-image `float32` diagnostic matched all 320 ordered neighbor indices and their squared distances bit for bit.

## Fit on one pinned core

Median milliseconds from nine timed calls per implementation after warm-up, with same-dtype input buffers already loaded. The norm buffers were identical between implementations.

| Fit path | Original (ms) | Optimized (ms) | Speedup |
|---|---:|---:|---:|
| Assembly `uint8`, no norms | 0.187 | 0.179 | 1.04× |
| Assembly `uint8`, eager norms | 27.118 | 27.102 | 1.00× |
| Assembly `float32`, eager norms | 85.536 | 85.290 | 1.00× |

## Reproduction

The original source is commit `224128a`. The benchmark needs a checkout of that source and the same MNIST archive used by the original runs. Both implementations used GCC 10.2.1. The benchmark reported zero process swap.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmarks/benchmark_zero2_optimization.py \
  /path/to/original-checkout ~/datasets/mnist/mnist.npz /path/to/new-results.json \
  --historical /path/to/original-checkout/reports/data/mnist-inference-sizes.json
~~~

[Raw timings and predictions](data/zero2-optimization/results.json) · [Environment and dataset checksum](data/zero2-optimization/environment.txt) · [Benchmark log](data/zero2-optimization/comparison.log) · [Original full-set results](data/mnist-inference-sizes.json)
