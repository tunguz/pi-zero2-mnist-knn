#pragma once

#include <stdint.h>

enum { MNIST_NN_CLASSES = 10 };
void mnist_nn_logits(const uint8_t *query, int32_t logits[MNIST_NN_CLASSES]);
uint8_t mnist_nn_predict(const uint8_t *query);
