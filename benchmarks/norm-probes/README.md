# Experimental norm loops

These are the assembly variants used while tuning the serial `uint8` squared-norm pass. The runnable implementation is in the [root assembly source](../../knn5_mnist_neon.S). The probe compiles each variant separately, checks that all return the same norms, and rotates the measurement order on CPU 2. Alignment-specific variants are skipped when the input buffer does not meet their requirements.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 benchmarks/norm-probes/benchmark_norm_kernels.py ~/datasets/mnist/mnist.npz initial
python3 benchmarks/norm-probes/benchmark_norm_kernels.py ~/datasets/mnist/mnist.npz prefetch
```

See the [recorded tuning results](../../reports/assembly-fit.md#prepared-norm-loop-optimization).
