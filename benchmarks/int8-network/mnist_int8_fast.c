#include <stdbool.h>
#include <string.h>

#include "dense.h"
#include "mnist_int8.h"
#include "nn_model.h"

#if !defined(MNIST_FAST_THUMB2)
#include <arm_neon.h>
#endif

enum { padded_outputs = (NN_OUTPUTS + dense_outputs - 1) / dense_outputs * dense_outputs };

_Static_assert(NN_INPUTS == 784 && NN_OUTPUTS == MNIST_NN_CLASSES, "Unexpected MNIST dimensions");
_Static_assert(NN_INPUTS % 16 == 0 && NN_HIDDEN % 16 == 0, "Depth must be a multiple of 16");
_Static_assert(NN_HIDDEN % dense_outputs == 0, "Hidden size must be a multiple of four");
_Static_assert(NN_HIDDEN_SHIFT > 0 && NN_HIDDEN_SHIFT <= 16, "Invalid rounding shift");

_Alignas(16) static dense_value packed_weight1[NN_HIDDEN * NN_INPUTS / inputs_per_value];
_Alignas(16) static dense_value packed_weight2[padded_outputs * NN_HIDDEN / inputs_per_value];

#if defined(MNIST_FAST_THUMB2)
static uint32_t pair(int8_t first, int8_t second)
{
    return (uint16_t)(int16_t)first | (uint32_t)(uint16_t)(int16_t)second << 16;
}
#endif

static void pack_weights(dense_value *dest, const int8_t *weights, unsigned depth, unsigned neurons)
{
    for (unsigned first = 0; first < neurons; first += dense_outputs) {
        for (unsigned group = 0; group < depth; group += dense_group_inputs) {
            for (unsigned lane = 0; lane < dense_outputs; ++lane) {
                unsigned row = first + lane;
                if (row < neurons) {
                    const int8_t *source = weights + row * depth + group;
#if defined(MNIST_FAST_THUMB2)
                    dest[0] = pair(source[0], source[2]);
                    dest[1] = pair(source[1], source[3]);
#else
                    memcpy(dest, source, dense_group_inputs);
#endif
                } else {
                    memset(dest, 0, dense_group_inputs / inputs_per_value * sizeof(*dest));
                }
                dest += dense_group_inputs / inputs_per_value;
            }
        }
    }
}

void mnist_nn_prepare(void)
{
    pack_weights(packed_weight1, nn_weight1, NN_INPUTS, NN_HIDDEN);
    pack_weights(packed_weight2, nn_weight2, NN_HIDDEN, NN_OUTPUTS);
}

#if defined(MNIST_FAST_THUMB2)
static void encode(dense_value *dest, const uint8_t *pixels, unsigned length, bool quantize)
{
    for (unsigned i = 0; i < length; i += 4) {
        uint32_t word, even, odd;
        memcpy(&word, pixels + i, sizeof(word));
        if (quantize) {
            word = (word >> 1) & UINT32_C(0x7f7f7f7f);
        }
        __asm__("uxtb16 %0, %1" : "=r"(even) : "r"(word));
        __asm__("uxtb16 %0, %1, ror #8" : "=r"(odd) : "r"(word));
        dest[0] = even;
        dest[1] = odd;
        dest += 2;
    }
}
#endif

static void dense(const dense_value *input, const dense_value *weights, unsigned depth,
                  const int32_t *bias, unsigned neurons, int32_t *scores)
{
    for (unsigned first = 0; first < neurons; first += dense_outputs) {
        int32_t sums[dense_outputs];
        for (unsigned lane = 0; lane < dense_outputs; ++lane) {
            unsigned row = first + lane;
            sums[lane] = row < neurons ? bias[row] : 0;
        }
        nn_dense4(input, weights, depth, sums);
        unsigned count = neurons - first;
        if (count > dense_outputs) {
            count = dense_outputs;
        }
        memcpy(scores + first, sums, count * sizeof(*sums));
        weights += dense_outputs * depth / inputs_per_value;
    }
}

void mnist_nn_logits(const uint8_t *query, int32_t logits[MNIST_NN_CLASSES])
{
    _Alignas(16) dense_value input[NN_INPUTS / inputs_per_value];
    _Alignas(16) dense_value hidden[NN_HIDDEN / inputs_per_value];
    _Alignas(16) int32_t accum[NN_HIDDEN];

#if defined(MNIST_FAST_THUMB2)
    encode(input, query, NN_INPUTS, true);
    dense(input, packed_weight1, NN_INPUTS, nn_bias1, NN_HIDDEN, accum);
    uint8_t quantized[NN_HIDDEN];
    for (unsigned i = 0; i < NN_HIDDEN; ++i) {
        int32_t value = accum[i] <= 0 ? 0 : (accum[i] + (1 << (NN_HIDDEN_SHIFT - 1))) >> NN_HIDDEN_SHIFT;
        quantized[i] = (uint8_t)(value > 127 ? 127 : value);
    }
    encode(hidden, quantized, NN_HIDDEN, false);
#else
    for (unsigned i = 0; i < NN_INPUTS; i += 16) {
        vst1q_s8(input + i, vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(query + i), 1)));
    }
    dense(input, packed_weight1, NN_INPUTS, nn_bias1, NN_HIDDEN, accum);
    for (unsigned i = 0; i < NN_HIDDEN; i += 16) {
        int16x8_t low = vcombine_s16(vqrshrn_n_s32(vld1q_s32(accum + i), NN_HIDDEN_SHIFT),
                                     vqrshrn_n_s32(vld1q_s32(accum + i + 4), NN_HIDDEN_SHIFT));
        int16x8_t high = vcombine_s16(vqrshrn_n_s32(vld1q_s32(accum + i + 8), NN_HIDDEN_SHIFT),
                                      vqrshrn_n_s32(vld1q_s32(accum + i + 12), NN_HIDDEN_SHIFT));
        int8x16_t quantized = vcombine_s8(vqmovn_s16(low), vqmovn_s16(high));
        vst1q_s8(hidden + i, vmaxq_s8(quantized, vdupq_n_s8(0)));
    }
#endif

    dense(hidden, packed_weight2, NN_HIDDEN, nn_bias2, NN_OUTPUTS, logits);
}

uint8_t mnist_nn_predict(const uint8_t *query)
{
    int32_t logits[MNIST_NN_CLASSES];
    mnist_nn_logits(query, logits);
    uint8_t best = 0;
    for (uint8_t i = 1; i < MNIST_NN_CLASSES; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}
