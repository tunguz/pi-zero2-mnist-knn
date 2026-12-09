#include <string.h>

#include "mnist_int8.h"
#include "nn_model.h"

_Static_assert(NN_INPUTS == 784 && NN_OUTPUTS == MNIST_NN_CLASSES, "Model dimensions differ from MNIST");
_Static_assert(NN_INPUTS % 16 == 0 && NN_HIDDEN % 16 == 0, "Packed dot product requires 16-byte groups");
_Static_assert(NN_HIDDEN_SHIFT > 0 && NN_HIDDEN_SHIFT <= 30, "Invalid hidden layer shift");

int32_t nn_dot_i8(const int8_t *input, const int8_t *weights, uint32_t count, int32_t bias);

void mnist_nn_logits(const uint8_t *query, int32_t logits[MNIST_NN_CLASSES])
{
    _Alignas(4) int8_t input[NN_INPUTS];
    _Alignas(4) int8_t hidden[NN_HIDDEN];
    for (unsigned i = 0; i < NN_INPUTS; i += 4) {
        uint32_t packed;
        memcpy(&packed, query + i, sizeof(packed));
        packed = (packed >> 1) & UINT32_C(0x7f7f7f7f);
        memcpy(input + i, &packed, sizeof(packed));
    }
    for (unsigned neuron = 0; neuron < NN_HIDDEN; ++neuron) {
        int32_t sum = nn_dot_i8(input, nn_weight1 + neuron * NN_INPUTS, NN_INPUTS, nn_bias1[neuron]);
        int32_t quantized = sum <= 0 ? 0 : (sum + (1 << (NN_HIDDEN_SHIFT - 1))) >> NN_HIDDEN_SHIFT;
        hidden[neuron] = (int8_t)(quantized > 127 ? 127 : quantized);
    }
    for (unsigned digit = 0; digit < NN_OUTPUTS; ++digit) {
        logits[digit] = nn_dot_i8(hidden, nn_weight2 + digit * NN_HIDDEN, NN_HIDDEN, nn_bias2[digit]);
    }
}

uint8_t mnist_nn_predict(const uint8_t *query)
{
    int32_t logits[MNIST_NN_CLASSES];
    mnist_nn_logits(query, logits);
    uint8_t best = 0;
    for (uint8_t digit = 1; digit < MNIST_NN_CLASSES; ++digit) {
        if (logits[digit] > logits[best]) {
            best = digit;
        }
    }
    return best;
}
