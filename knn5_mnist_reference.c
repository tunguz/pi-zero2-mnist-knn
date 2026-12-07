#include <stdint.h>

enum { pixels = 28 * 28, neighbors = 5, classes = 10 };

int knn5_mnist_neighbors_c(const uint8_t *train, uint32_t n_train,
                          const uint8_t *query, uint32_t indices[neighbors],
                          uint32_t distances[neighbors])
{
    if (n_train < neighbors) {
        return -1;
    }
    for (int position = 0; position < neighbors; ++position) {
        indices[position] = UINT32_MAX;
        distances[position] = UINT32_MAX;
    }
    for (uint32_t row = 0; row < n_train; ++row, train += pixels) {
        uint32_t distance = 0;
        for (int pixel = 0; pixel < pixels; ++pixel) {
            int difference = (int)train[pixel] - (int)query[pixel];
            distance += (uint32_t)(difference * difference);
        }
        if (distance >= distances[neighbors - 1]) {
            continue;
        }
        int position = neighbors - 1;
        while (position > 0 && distance < distances[position - 1]) {
            distances[position] = distances[position - 1];
            indices[position] = indices[position - 1];
            --position;
        }
        distances[position] = distance;
        indices[position] = row;
    }
    return 0;
}

int knn5_mnist_predict_c(const uint8_t *train, uint32_t n_train,
                        const uint8_t *labels, const uint8_t *queries,
                        uint32_t n_queries, uint8_t *predictions)
{
    if (n_train < neighbors) {
        return -1;
    }
    for (uint32_t row = 0; row < n_queries; ++row, queries += pixels) {
        uint32_t indices[neighbors], distances[neighbors];
        int votes[classes] = {0};
        knn5_mnist_neighbors_c(train, n_train, queries, indices, distances);
        for (int position = 0; position < neighbors; ++position) {
            uint8_t label = labels[indices[position]];
            if (label >= classes) {
                return -1;
            }
            ++votes[label];
        }
        uint8_t winner = 0;
        for (uint8_t label = 1; label < classes; ++label) {
            if (votes[label] > votes[winner]) {
                winner = label;
            }
        }
        predictions[row] = winner;
    }
    return 0;
}
