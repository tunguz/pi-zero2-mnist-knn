# Packed int8 MNIST inference on Pi Zero 2 W

The Cortex-A53 kernel uses NEON widening multiplies. Each pair of products fits in signed 16 bits because activations are in [0, 127]. The kernel widens the paired products into 32-bit accumulators.

Both dense layers share the input loads across four output neurons. The build uses the bundled weights and biases. The original and packed runs use the same input quantization, hidden activation, and classification rules. In an application, call `mnist_nn_prepare()` once before starting inference or creating workers.

## Reproduce the benchmark

Use GCC and Python 3 with NumPy. Run from this directory on the Pi with the official Keras `mnist.npz` archive. The verifier checks the archive checksum and generates independent integer reference scores from the bundled weights.

```bash
benchdir=$(mktemp -d /dev/shm/mnist-int8.XXXXXX)
export TMPDIR="$benchdir"
python3 capture.py prepare /path/to/mnist.npz "$benchdir/assets"
./build.sh "$benchdir/baseline"
MNIST_INT8_FAST=1 ./build.sh "$benchdir/packed"

for model in baseline packed; do
  for pair in 1-2 3-4; do
    first="${pair%-*}"
    second="${pair#*-}"
    capture="$benchdir/$model-$pair.capture"
    "$benchdir/$model" "$benchdir/assets/images.u8" "$first" "$second" > "$capture"
    python3 capture.py linux "$capture" "$benchdir/assets" "$benchdir/$model-$pair.json"
  done
done
```

The build uses Cortex-A53 flags on 32-bit ARMv7 Linux.

The harness pins workers in CPU order 2, 3, 1, 0. It warms up each core count, then times input quantization, both dense layers, class selection, and worker synchronization. Weight packing, file loading, and output verification are outside the timer. Each full pass totals 79 batches, with up to 128 images per batch. Reported speedups use the unrounded median times from three passes.

[Original, 1–2 cores](results/baseline-1-2.json) · [Packed, 1–2 cores](results/packed-1-2.json) · [Original, 3–4 cores](results/baseline-3-4.json) · [Packed, 3–4 cores](results/packed-3-4.json)

[Published timing table](../../README.md#full-mnist-int8-neural-network) · [Model training and reference results](https://github.com/tunguz/pico2-mnist-benchmarks/tree/main/experiments/pico2-mnist-int8-network)
