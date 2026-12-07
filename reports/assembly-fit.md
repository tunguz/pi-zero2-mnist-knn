# Assembly fit and tuning on the Pi

## Initial assembly and C comparison

The first assembly classifier computed exact squared distances directly from `uint8` and used all 60,000 training images. Both implementations ran on one thread. GCC vectorized the C reference with `-O3`.

| Test images | NEON assembly | Optimized C | Correct, both |
|---:|---:|---:|---:|
| 128, median of 3 runs | 5.043 s | 8.793 s | 126/128 |
| 256, one run | 10.074 s | 17.527 s | 251/256 |

Predicted labels agreed on every image in both samples. The assembly was 1.74× faster than the C reference in both runs. The earlier scikit-learn first-256 result was 16.78 s using a disk-backed `float32` array.

## Initial in-memory assembly fits

The prepared `uint8` model borrowed the original pixel and label buffers and allocated 234.4 KiB for 60,000 squared norms, for a total of 45.15 MiB. A standalone one-worker fit had a median of 36.62 ms. The installed two-worker harness gave 22.33 ms. Neither used swap.

| Comparison | Assembly | scikit-learn |
|---|---:|---:|
| `uint8`, paired initial two-worker assembly | 22.49 ms | 25.49 ms |
| `uint8`, paired initial one-worker assembly | 40.71 ms | 25.49 ms |
| `uint8`, headless paired two-worker assembly | 21.99 ms | 25.39 ms |
| `float32`, headless paired two-worker assembly | 82.80 ms | 165.90 ms |
| `uint8`, both pinned to CPU 2 | 37.205 ms | 25.399 ms |
| `float32`, both pinned to CPU 2 | 85.560 ms | 165.913 ms |

For the headless paired runs, assembly used cores 2 and 3, and scikit-learn fitted on core 2. The single-core rerun pinned both to core 2. These runs used the same in-memory array within each dtype. The normalized `float32` assembly fit used 179.73 MiB including images, labels, norms, and model state. It also ran with the desktop active using the standard-library loader and zero swap.

## Prepared norm-loop optimization

The first probe used one pinned core and compared each variant's norms against the original serial result.

| UInt8 kernel probe | Median per 60,000 images |
|---|---:|
| Original 16-pixel loop | 36.494 ms |
| 32-pixel loads, no software prefetch | 28.710 ms |
| 32-pixel loads, 256-byte prefetch | 27.379 ms |
| 32-pixel loads, 512-byte prefetch | 27.117 ms |

A follow-up measured 26.933 ms for a register-multiple load, 27.126 ms with 1,024-byte prefetch, 27.109 ms with 768-byte prefetch, 27.653 ms for the larger unroll, and 27.139 ms for the 512-byte baseline in that run. The aligned-load probe found that the original NumPy buffer was not guaranteed 16-byte aligned. The shipped loop uses the wider loads and 512-byte prefetch, which were measured with unaligned-input correctness coverage.

## Zero-copy fit and optional preparation

The optimized `uint8` fit validates digit labels with NEON and retains the original image array. Norms are optional, and inference can search either with direct distances or after a separate preparation step.

| Fit, same pinned core | Assembly | scikit-learn |
|---|---:|---:|
| `uint8`, zero-copy assembly | 0.335 ms | 24.942 ms |
| `uint8`, assembly with eager norms | 27.162 ms | 24.942 ms |
| `float32`, assembly with eager norms | 85.641 ms | 165.677 ms |

The table reports nine fits after warm-up, with zero swap. Scikit-learn's fit skips the squared-norm pass. The `uint8` prepared path performs that additional pass. An independent fit-only verification gave a 0.209 ms zero-copy median, with 44.92 MiB for the images, labels, and model.

[Paired benchmark](../benchmarks/compare_pi_assembly_sklearn_fit.py) · [Experimental assembly kernels](../benchmarks/norm-probes)
