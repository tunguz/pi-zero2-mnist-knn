#include <arm_neon.h>
#include "dense.h"

#if defined(__ARM_FEATURE_DOTPROD)
void nn_dense4(const dense_value *input, const dense_value *weights, unsigned depth, int32_t sums[4])
{
    int32x4_t s0 = vld1q_s32(sums);
    int32x4_t s1 = vdupq_n_s32(0);
    int32x4_t s2 = vdupq_n_s32(0);
    int32x4_t s3 = vdupq_n_s32(0);
    for (unsigned i = 0; i < depth; i += 16) {
        int8x16_t pixels = vld1q_s8(input + i);
        s0 = vdotq_laneq_s32(s0, vld1q_s8(weights), pixels, 0);
        s1 = vdotq_laneq_s32(s1, vld1q_s8(weights + 16), pixels, 1);
        s2 = vdotq_laneq_s32(s2, vld1q_s8(weights + 32), pixels, 2);
        s3 = vdotq_laneq_s32(s3, vld1q_s8(weights + 48), pixels, 3);
        weights += 64;
    }
    vst1q_s32(sums, vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}
#else
static inline int32x4_t mac16(int32x4_t sum, int8x8_t low, int8x8_t high, const int8_t *weights)
{
    int16x8_t products = vmull_s8(low, vld1_s8(weights));
    // Input and hidden activations are 0..127, so two int8 products fit in int16.
    products = vmlal_s8(products, high, vld1_s8(weights + 8));
    return vpadalq_s16(sum, products);
}

static inline int32x2_t partial_sums(int32x4_t lanes)
{
    return vadd_s32(vget_low_s32(lanes), vget_high_s32(lanes));
}

void nn_dense4(const dense_value *input, const dense_value *weights, unsigned depth, int32_t sums[4])
{
    int32x4_t s0 = vdupq_n_s32(0);
    int32x4_t s1 = vdupq_n_s32(0);
    int32x4_t s2 = vdupq_n_s32(0);
    int32x4_t s3 = vdupq_n_s32(0);
    for (unsigned i = 0; i < depth; i += 16) {
        int8x16_t pixels = vld1q_s8(input + i);
        int8x8_t low = vget_low_s8(pixels);
        int8x8_t high = vget_high_s8(pixels);
        s0 = mac16(s0, low, high, weights);
        s1 = mac16(s1, low, high, weights + 16);
        s2 = mac16(s2, low, high, weights + 32);
        s3 = mac16(s3, low, high, weights + 48);
        weights += 64;
    }
    int32x2_t first = vpadd_s32(partial_sums(s0), partial_sums(s1));
    int32x2_t second = vpadd_s32(partial_sums(s2), partial_sums(s3));
    vst1q_s32(sums, vaddq_s32(vld1q_s32(sums), vcombine_s32(first, second)));
}
#endif
