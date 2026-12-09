#pragma once

#include <stddef.h>
#include <stdint.h>

#include "mnist_int8.h"

#ifdef MNIST_INT8_FAST
void mnist_nn_prepare(void);
#endif

enum { test_images = 10000, batch_images = 128, image_bytes = 784, repeats = 3 };

typedef struct {
    uint8_t labels[batch_images];
    int32_t scores[batch_images][MNIST_NN_CLASSES];
} batch_output;

static inline unsigned chunk_size(unsigned first)
{
    unsigned remaining = test_images - first;
    return remaining < batch_images ? remaining : batch_images;
}

static inline void classify_chunk(const uint8_t *pixels, batch_output *output,
                                  unsigned count, unsigned start, unsigned step)
{
    for (unsigned i = start; i < count; i += step) {
        int32_t *scores = output->scores[i];
        mnist_nn_logits(pixels + i * image_bytes, scores);
        uint8_t best = 0;
        for (uint8_t j = 1; j < MNIST_NN_CLASSES; ++j) {
            if (scores[j] > scores[best]) {
                best = j;
            }
        }
        output->labels[i] = best;
    }
}

static inline void crc_table(uint32_t table[256])
{
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t value = i;
        for (unsigned bit = 0; bit < 8; ++bit) {
            value = (value >> 1) ^ ((value & 1) ? UINT32_C(0xedb88320) : 0u);
        }
        table[i] = value;
    }
}

static inline uint32_t chunk_crc(const uint32_t table[256], const uint8_t *data, size_t length)
{
    uint32_t value = UINT32_MAX;
    for (size_t i = 0; i < length; ++i) {
        value = table[(value ^ data[i]) & 255u] ^ (value >> 8);
    }
    return value ^ UINT32_MAX;
}
