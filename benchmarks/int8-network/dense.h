#pragma once

#include <stdint.h>

enum { dense_outputs = 4 };

#if defined(MNIST_FAST_THUMB2)
typedef uint32_t dense_value;
enum { dense_group_inputs = 4, inputs_per_value = 2 };
#elif defined(__ARM_FEATURE_DOTPROD)
typedef int8_t dense_value;
enum { dense_group_inputs = 4, inputs_per_value = 1 };
#else
typedef int8_t dense_value;
enum { dense_group_inputs = 16, inputs_per_value = 1 };
#endif

/* Compute four output neurons. The caller initializes the four sums with bias.
 * Depth is in pixels and is a positive multiple of 16.
 */
void nn_dense4(const dense_value *input, const dense_value *weights, unsigned depth, int32_t sums[4]);

/* Pack the immutable exported weights once, before calling inference. */
void mnist_nn_prepare(void);
