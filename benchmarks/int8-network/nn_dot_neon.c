#include <arm_neon.h>
#include <stdint.h>

/* The shared model passes 784 or 64 entries. The accumulator bounds
 * are checked when the model is exported.
 */
int32_t nn_dot_i8(const int8_t *input, const int8_t *weights, uint32_t count, int32_t bias)
{
    int32x4_t low = vdupq_n_s32(0);
    int32x4_t high = vdupq_n_s32(0);
    for (uint32_t i = 0; i < count; i += 16) {
        int8x16_t x = vld1q_s8(input + i);
        int8x16_t w = vld1q_s8(weights + i);
#if defined(__ARM_FEATURE_DOTPROD)
        low = vdotq_s32(low, x, w);
#else
        low = vpadalq_s16(low, vmull_s8(vget_low_s8(x), vget_low_s8(w)));
        high = vpadalq_s16(high, vmull_s8(vget_high_s8(x), vget_high_s8(w)));
#endif
    }
    int32x4_t sum = vaddq_s32(low, high);
    int32x2_t lanes = vadd_s32(vget_low_s32(sum), vget_high_s32(sum));
    return bias + vget_lane_s32(lanes, 0) + vget_lane_s32(lanes, 1);
}
