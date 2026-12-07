# Multicore fit and norm preparation on the Pi

## Earlier two-versus-four comparisons

All runs used 60,000 images in RAM. Workers were pinned to distinct cores.

| Representation and fit path | Two workers | Four workers |
|---|---:|---:|
| Earlier `uint8` assembly with eager norms | 21.960 ms | 24.115 ms |
| `float32` assembly with eager norms | 82.11 ms | 89.08 ms |

The earlier `uint8` run used nine timed fits after warm-up. Two workers ranged from 21.836 to 22.840 ms, and four workers ranged from 23.930 to 24.244 ms. The typical CPU use was 1.93 and 3.71 cores, respectively. The `float32` run used seven fits per case, with ranges of 81.89–82.97 ms and 88.73–89.40 ms. Norms matched across worker counts.

## Final norm-mode matrix

These assembly timings use the optimized `uint8` kernel. CPU order was 2, 3, 1, 0. Each case used nine timed fits after warm-up and zero swap. The deferred total includes the initial fit and the subsequent norm pass. Scikit-learn 1.6.1 was timed separately on core 2, and the table reports its `n_jobs` settings. That setting controls neighbor search, so fit times stayed flat.

| Assembly workers / scikit-learn `n_jobs` | Assembly `uint8` no norms | Assembly `uint8` eager norms | Assembly `uint8` deferred total | scikit-learn `uint8` | Assembly `float32` eager norms | scikit-learn `float32` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.268 ms | 27.094 ms | 27.270 ms | 25.180 ms | 85.471 ms | 165.758 ms |
| 2 | 0.737 ms | 24.369 ms | 24.353 ms | 25.181 ms | 82.883 ms | 165.775 ms |
| 3 | 1.044 ms | 26.062 ms | 26.152 ms | 25.183 ms | 86.101 ms | 165.663 ms |
| 4 | 1.448 ms | 27.686 ms | 27.475 ms | 25.126 ms | 90.184 ms | 165.747 ms |

| Norm-preparation workers | Initial `uint8` fit | Deferred norm pass |
|---:|---:|---:|
| 1 | 0.266 ms | 27.004 ms |
| 2 | 0.265 ms | 24.089 ms |
| 3 | 0.266 ms | 25.887 ms |
| 4 | 0.262 ms | 27.258 ms |

Two workers gave the shortest preparation times in these runs. The zero-copy fit was shortest with one worker. All eager and deferred norm arrays matched their serial references.

[Norm-modes benchmark](../benchmarks/benchmark_pi_norm_modes.py) · [Scikit-learn RAM and n_jobs benchmark](../benchmarks/sklearn_fit_ram.py)
