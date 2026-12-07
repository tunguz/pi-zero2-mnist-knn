# Scikit-learn baselines on the Pi

## Iris smoke test

Scikit-learn 1.6.1 imported with Python 3.9.2. A standardized logistic regression fit 120 Iris training samples and classified 28 of 30 held-out samples correctly, or **93.3%**. Fit and prediction together took **0.113 s**, after imports. [Smoke test source](../benchmarks/sklearn_iris_smoke.py)

## MNIST fit

All runs used 60,000 training images, brute-force Euclidean 5-NN, and five fresh scikit-learn fits. Fit timings exclude preprocessing.

| Training representation | Median fit | Range |
|---|---:|---:|
| Disk-backed normalized `float32` | 8.2032 s | 4.8401–12.5894 s |
| In-memory `uint8` | 41.290 ms | 40.908–82.451 ms |
| In-memory normalized `float32` | 183.680 ms | 182.501–430.492 ms |

- Disk-backed fit runs in seconds were 8.2032, 7.2782, 4.8401, 12.1273, and 12.5894. Preparation took 54.724 s. The first 256 predictions took 16.78 s. The larger prediction run was stopped before a full-set accuracy could be measured.
- The `uint8` images and labels used 45.32 MiB and loaded in 2.211 s. Fit runs in milliseconds were 82.451, 41.290, 41.491, 40.979, and 40.908.
- The `float32` image array needed 179.44 MiB. With the desktop active, an initial preflight observed 172.8 MiB available after importing scikit-learn and skipped allocation. With the desktop temporarily stopped, there was 240.8 MiB available. Images and labels occupied 179.9 MiB, preparation took 3.514 s, and the process used zero swap.
- The in-memory `float32` fits took 430.492, 183.680, 182.501, 182.882, and 186.928 ms. Compared with the disk-backed `float32` result, the in-memory median was 44.7× faster. In RAM, the `float32` median was 4.45× the `uint8` median in these runs.

See the [disk-backed benchmark](../benchmarks/benchmark_pi_mnist_knn.py), [streamed float32 RAM benchmark](../benchmarks/benchmark_mnist_float32_ram.py), and [RAM baseline](../benchmarks/sklearn_fit_ram.py).
