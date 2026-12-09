#define _GNU_SOURCE
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "batch.h"

enum { max_cores = 4, initial_warmups = 128 };
static const int cpu_order[max_cores] = {2, 3, 1, 0};

_Alignas(16) static uint8_t queries[test_images * image_bytes];
static batch_output outputs[2];
static uint32_t crc[256];

typedef struct worker_pool worker_pool;

typedef struct {
    worker_pool *pool;
    unsigned index;
} worker_args;

struct worker_pool {
    unsigned cores;
    pthread_t threads[max_cores - 1];
    worker_args args[max_cores - 1];
    pthread_barrier_t ready;
    pthread_barrier_t done;
    const uint8_t *pixels;
    batch_output *output;
    unsigned count;
    bool stopped;
};

static void check(bool condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void pin_cpu(int cpu)
{
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    check(sched_setaffinity(0, sizeof(mask), &mask) == 0 && sched_getcpu() == cpu,
          "Could not pin inference to the requested CPU");
}

static uint64_t time_ns(void)
{
    struct timespec time;
    check(clock_gettime(CLOCK_MONOTONIC_RAW, &time) == 0, "Clock read failed");
    return (uint64_t)time.tv_sec * 1000000000u + (uint64_t)time.tv_nsec;
}

static void *worker(void *context)
{
    const worker_args *args = context;
    worker_pool *pool = args->pool;
    pin_cpu(cpu_order[args->index]);
    while (true) {
        pthread_barrier_wait(&pool->ready);
        if (pool->stopped) {
            return NULL;
        }
        classify_chunk(pool->pixels, pool->output, pool->count, args->index, pool->cores);
        pthread_barrier_wait(&pool->done);
    }
}

static void start_workers(worker_pool *pool)
{
    if (pool->cores == 1) {
        return;
    }
    check(pthread_barrier_init(&pool->ready, NULL, pool->cores) == 0, "Start barrier initialization failed");
    check(pthread_barrier_init(&pool->done, NULL, pool->cores) == 0, "End barrier initialization failed");
    for (unsigned i = 1; i < pool->cores; ++i) {
        pool->args[i - 1] = (worker_args){pool, i};
        check(pthread_create(&pool->threads[i - 1], NULL, worker, &pool->args[i - 1]) == 0,
              "Worker creation failed");
    }
}

static void stop_workers(worker_pool *pool)
{
    if (pool->cores == 1) {
        return;
    }
    pool->stopped = true;
    pthread_barrier_wait(&pool->ready);
    for (unsigned i = 1; i < pool->cores; ++i) {
        check(pthread_join(pool->threads[i - 1], NULL) == 0, "Worker join failed");
    }
    pthread_barrier_destroy(&pool->ready);
    pthread_barrier_destroy(&pool->done);
}

static uint64_t time_batch(worker_pool *pool, const uint8_t *pixels, unsigned count)
{
    pool->pixels = pixels;
    pool->count = count;
    uint64_t start = time_ns();
    if (pool->cores > 1) {
        pthread_barrier_wait(&pool->ready);
    }
    classify_chunk(pixels, pool->output, count, 0, pool->cores);
    if (pool->cores > 1) {
        pthread_barrier_wait(&pool->done);
    }
    return time_ns() - start;
}

static unsigned parse_cores(const char *argument)
{
    char *end;
    unsigned long cores = strtoul(argument, &end, 10);
    check(end != argument && *end == '\0' && cores >= 1 && cores <= max_cores,
          "Core count must be between 1 and 4");
    return (unsigned)cores;
}

static void send_output(const batch_output *output, unsigned count)
{
    check(fwrite(output->labels, 1, count, stdout) == count &&
          fwrite(output->scores, sizeof(output->scores[0]), count, stdout) == count,
          "Could not write all predictions and class scores");
}

int main(int argc, char **argv)
{
    check(argc == 2 || argc == 4, "Usage: full-benchmark IMAGES_U8 [FIRST_CORES SECOND_CORES]");
    worker_pool pools[2] = {
        {.cores = 1, .output = &outputs[0]},
        {.cores = 2, .output = &outputs[1]},
    };
    if (argc == 4) {
        pools[0].cores = parse_cores(argv[2]);
        pools[1].cores = parse_cores(argv[3]);
        check(pools[0].cores < pools[1].cores, "Specify core counts in increasing order");
    }
    FILE *input = fopen(argv[1], "rb");
    check(input != NULL, "Could not open the test images");
    check(fread(queries, 1, sizeof(queries), input) == sizeof(queries) &&
          fgetc(input) == EOF && !ferror(input), "Expected exactly 10,000 uncompressed 784-byte images");
    check(fclose(input) == 0, "Could not close the test images");
    crc_table(crc);

#ifdef MNIST_INT8_FAST
    mnist_nn_prepare();
#endif
    pin_cpu(cpu_order[0]);
    for (unsigned i = 0; i < 2; ++i) {
        start_workers(&pools[i]);
        for (unsigned warm = 0; warm < initial_warmups; ++warm) {
            time_batch(&pools[i], queries, batch_images);
        }
    }
#if defined(MNIST_INT8_FAST) && defined(__ARM_FEATURE_DOTPROD)
    puts("ENV,kernel,NEON four-neuron SDOT");
#elif defined(MNIST_INT8_FAST)
    puts("ENV,kernel,NEON four-neuron widening multiply");
#elif defined(__ARM_FEATURE_DOTPROD)
    puts("ENV,kernel,NEON SDOT");
#else
    puts("ENV,kernel,NEON widening multiply");
#endif
    printf("ENV,core_counts,%u %u\n", pools[0].cores, pools[1].cores);
    printf("ENV,cpu_order");
    for (unsigned i = 0; i < pools[1].cores; ++i) {
        printf("%c%d", i == 0 ? ',' : ' ', cpu_order[i]);
    }
    putchar('\n');
    printf("ENV,initial_warmup_batches_per_core_mode,%u\n", initial_warmups);
    printf("START,0,%u,%u,%u\n", test_images, batch_images, repeats);
    for (unsigned trial = 0; trial < repeats; ++trial) {
        for (unsigned first = 0; first < test_images; first += batch_images) {
            unsigned count = chunk_size(first);
            const uint8_t *pixels = queries + first * image_bytes;
            uint32_t checksum = chunk_crc(crc, pixels, count * image_bytes);
            if (first == 0) {
                time_batch(&pools[0], pixels, count);
                time_batch(&pools[1], pixels, count);
            }
            unsigned first_slot = (trial + first / batch_images) % 2;
            unsigned second_slot = 1 - first_slot;
            uint64_t timing[2];
            timing[first_slot] = time_batch(&pools[first_slot], pixels, count);
            timing[second_slot] = time_batch(&pools[second_slot], pixels, count);
            printf("CHUNK,%u,%u,%u,%08" PRIx32 ",%" PRIu64 ",%" PRIu64 "\n",
                   trial, first, count, checksum, timing[0], timing[1]);
            send_output(&outputs[0], count);
            send_output(&outputs[1], count);
        }
    }
    puts("DONE");
    check(fflush(stdout) == 0, "Could not flush benchmark output");
    stop_workers(&pools[0]);
    stop_workers(&pools[1]);
    return 0;
}
