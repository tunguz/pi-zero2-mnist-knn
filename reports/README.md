# Raspberry Pi benchmark archive

These reports record the measured Pi Zero 2 W experiments in chronological order. Historical values describe the implementation and conditions named in each report. The current source incorporates subsequent optimizations.

| Report | Coverage |
|---|---|
| [Scikit-learn baselines](sklearn-baselines.md) | Iris smoke test, disk-backed MNIST, in-RAM `uint8` and `float32` fits |
| [Assembly fit and tuning](assembly-fit.md) | The C reference comparison, initial prepared fits, single-core comparison, and norm-loop experiments |
| [Multicore fit and norm preparation](multicore-fit.md) | One through four workers, eager and deferred preparation, and scikit-learn `n_jobs` |
| [Inference](inference.md) | Distance and neighbor checks on 64 images, and timings and accuracy on 1, 16, 128, and all 10,000 test images |
| [Full inference measurements](data/mnist-inference-sizes.json) | Individual timing runs, counts correct, and predicted digit labels |
| [ARM32 optimization comparison](zero2-optimization.md) | Original and optimized fit and inference timing, with full-set prediction agreement |

The MNIST experiments use the canonical 60,000 training images and 10,000 test images. Inference and fit timings cover the measured operation after loading and conversion. Any additional work included in a fit, such as building norms, is called out where it matters.
