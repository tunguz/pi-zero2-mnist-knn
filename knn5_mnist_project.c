#include <arm_neon.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    pixels = 784, classes = 10, neighbors = 5, pooled_pixels = 196,
    projected_size = 208, training_block = 256, query_block = 64,
};

typedef struct {
    const uint8_t *images;
    const uint8_t *labels;
    const uint32_t *norms;
    uint32_t rows;
} Model;

typedef struct {
    uint32_t indices[neighbors];
    uint32_t distances[neighbors];
    uint32_t projected_limit;
} Nearest;

extern int knn5_mnist_predict_small(const Model *, const uint8_t *, uint32_t, uint8_t *);
extern uint32_t knn5_u8_pair(const uint8_t *, const uint8_t *, bool dot_product);
extern uint32_t knn5_u8_norm(const uint8_t *);

static void project(const uint8_t *image, uint8_t *output)
{
    for (unsigned row = 0; row < 14; ++row, image += 56, output += 14) {
        uint16x8_t a = vpaddlq_u8(vld1q_u8(image));
        uint16x8_t b = vpaddlq_u8(vld1q_u8(image + 12));
        a = vpadalq_u8(a, vld1q_u8(image + 28));
        b = vpadalq_u8(b, vld1q_u8(image + 40));
        vst1_u8(output, vshrn_n_u16(a, 2));
        vst1_u8(output + 6, vshrn_n_u16(b, 2));
    }
    memset(output, 0, projected_size - pooled_pixels);
}

static uint32_t project_distance(const uint8_t *train, const uint8_t *query)
{
    uint32x4_t lo = vdupq_n_u32(0), hi = vdupq_n_u32(0);
    for (unsigned start = 0; start < projected_size; start += 16) {
        uint8x16_t difference = vabdq_u8(vld1q_u8(train + start), vld1q_u8(query + start));
        uint8x8_t a = vget_low_u8(difference), b = vget_high_u8(difference);
        lo = vpadalq_u16(lo, vmull_u8(a, a));
        hi = vpadalq_u16(hi, vmull_u8(b, b));
    }
    uint32x4_t sum = vaddq_u32(lo, hi);
    uint32x2_t halves = vadd_u32(vget_low_u32(sum), vget_high_u32(sum));
    return vget_lane_u32(vpadd_u32(halves, halves), 0);
}

static void insert(Nearest *best, uint32_t row, uint32_t distance)
{
    unsigned slot = neighbors - 1;
    if (distance >= best->distances[slot]) {
        return;
    }
    uint32_t previous_limit = best->distances[slot];
    for (; slot && distance < best->distances[slot - 1]; --slot) {
        best->distances[slot] = best->distances[slot - 1];
        best->indices[slot] = best->indices[slot - 1];
    }
    best->distances[slot] = distance;
    best->indices[slot] = row;
    if (best->distances[neighbors - 1] < previous_limit) {
        /* Cauchy–Schwarz bounds the exact distance below by twice the
         * distance between true 2×2 means. Flooring the means adds
         * less than sqrt(196) = 14 to the projected distance.
         */
        double maximum = sqrt((double)best->distances[neighbors - 1]) * 0.5 + 14.0;
        best->projected_limit = (uint32_t)(maximum * maximum) + 1;
    }
}

static int vote(const uint8_t *labels, const Nearest *best, uint8_t *output)
{
    unsigned counts[classes] = {0};
    for (unsigned k = 0; k < neighbors; ++k) {
        uint8_t label = labels[best->indices[k]];
        if (label >= classes) {
            return -1;
        }
        ++counts[label];
    }
    uint8_t winner = 0;
    for (uint8_t label = 1; label < classes; ++label) {
        if (counts[label] > counts[winner]) {
            winner = label;
        }
    }
    *output = winner;
    return 0;
}

static int predict_projected(const Model *model, const uint8_t *queries,
                             uint32_t count, uint8_t *output)
{
    uint8_t projected_queries[query_block][projected_size];
    uint8_t projected_train[training_block][projected_size];
    Nearest nearest[query_block];
    uint32_t query_norm[query_block];
    for (uint32_t query = 0; query < count; ++query) {
        const uint8_t *image = queries + (size_t)query * pixels;
        project(image, projected_queries[query]);
        nearest[query].projected_limit = UINT32_MAX;
        for (unsigned slot = 0; slot < neighbors; ++slot) {
            nearest[query].distances[slot] = UINT32_MAX;
            nearest[query].indices[slot] = UINT32_MAX;
        }
        if (model->norms) {
            query_norm[query] = knn5_u8_norm(image);
        }
    }

    for (uint32_t first = 0; first < model->rows;) {
        uint32_t rows = model->rows - first;
        if (rows > training_block) {
            rows = training_block;
        }
        const uint8_t *train = model->images + (size_t)first * pixels;
        for (uint32_t row = 0; row < rows; ++row) {
            project(train + (size_t)row * pixels, projected_train[row]);
        }
        for (uint32_t query = 0; query < count; ++query) {
            const uint8_t *image = queries + (size_t)query * pixels;
            Nearest *best = &nearest[query];
            for (uint32_t row = 0; row < rows; ++row) {
                if (project_distance(projected_train[row], projected_queries[query]) >= best->projected_limit) {
                    continue;
                }
                uint32_t distance = knn5_u8_pair(train + (size_t)row * pixels, image, model->norms != NULL);
                if (model->norms) {
                    distance = model->norms[first + row] + query_norm[query] - 2 * distance;
                }
                insert(best, first + row, distance);
            }
        }
        first += rows;
    }

    for (uint32_t query = 0; query < count; ++query) {
        if (vote(model->labels, &nearest[query], output + query)) {
            return -1;
        }
    }
    return 0;
}

int knn5_mnist_predict_fitted(const Model *model, const uint8_t *queries,
                              uint32_t count, uint8_t *output)
{
    if (model->rows < neighbors) {
        return -1;
    }
    for (uint32_t first = 0; first < count;) {
        uint32_t rows = count - first;
        if (rows > query_block) {
            rows = query_block;
        }
        const uint8_t *batch = queries + (size_t)first * pixels;
        int status = rows >= 8
            ? predict_projected(model, batch, rows, output + first)
            : knn5_mnist_predict_small(model, batch, rows, output + first);
        if (status) {
            return status;
        }
        first += rows;
    }
    return 0;
}

int knn5_mnist_predict(const uint8_t *train, uint32_t count, const uint8_t *labels,
                      const uint8_t *queries, uint32_t query_count, uint8_t *output)
{
    Model model = {train, labels, NULL, count};
    return knn5_mnist_predict_fitted(&model, queries, query_count, output);
}
