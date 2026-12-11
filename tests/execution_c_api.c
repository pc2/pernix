#include <pernix/pernix.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main(void) {
    enum { blocks = 7, count = 42 * blocks };
    float input[count], output[count];
    double input64[count], output64[count];
    u8 sequential[64 * blocks], parallel[64 * blocks];
    u8 sequential64[64 * blocks], parallel64[64 * blocks];
    for (int i = 0; i < count; ++i) {
        input[i] = (float)((i % 21) - 10) / 8.0f;
        input64[i] = (double)((i % 21) - 10) / 8.0;
    }
    pernix_dispatcher* dispatcher = NULL;
    CHECK(pernix_dispatcher_create(PERNIX_BACKEND_FALLBACK, &dispatcher) == PERNIX_STATUS_OK);
    pernix_execution_options options = {sizeof(options), PERNIX_EXECUTION_OPENMP, 4, PERNIX_EXECUTION_FORCE_PARALLEL, 0};
    pernix_execution_report report = {.struct_size = sizeof(report)};
    if (!pernix_openmp_available()) {
        CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, blocks, &options, &report) ==
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        options.policy = PERNIX_EXECUTION_SEQUENTIAL;
    }
    CHECK(pernix_compress_blocks_f32(dispatcher, 12, 64, input, 4.0f, sequential, blocks) == PERNIX_STATUS_OK);
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, blocks, &options, &report) == PERNIX_STATUS_OK);
    CHECK(memcmp(sequential, parallel, sizeof(sequential)) == 0);
    CHECK(report.effective_policy == (u32)options.policy && report.actual_threads >= 1);
    CHECK(pernix_decompress_blocks_f32_ex(dispatcher, 12, 64, parallel, 0.25f, output, blocks, true, &options, &report) == PERNIX_STATUS_OK);
    options.flags = 2;
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, blocks, &options, &report) == PERNIX_STATUS_INVALID_ARGUMENT);
    options.flags = 0;
    options.threads = UINT_MAX;
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, blocks, &options, &report) == PERNIX_STATUS_INVALID_ARGUMENT);
    options.threads = 4;
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, input, blocks, &options, &report) == PERNIX_STATUS_INVALID_ARGUMENT);
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 33, 64, input, 4.0f, parallel, blocks, &options, &report) == PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH);
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 0.0f, parallel, blocks, &options, &report) == PERNIX_STATUS_INVALID_ARGUMENT);
    options.struct_size = 0;
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, blocks, &options, &report) ==
          PERNIX_STATUS_INVALID_ARGUMENT);
    options.struct_size = sizeof(options);
    CHECK(pernix_compress_blocks_f32_ex(dispatcher, 12, 64, input, 4.0f, parallel, 0, &options, &report) ==
          PERNIX_STATUS_INVALID_ARGUMENT);

    CHECK(pernix_compress_blocks_f64(dispatcher, 12, 64, input64, 4.0, sequential64, blocks) == PERNIX_STATUS_OK);
    CHECK(pernix_compress_blocks_f64_ex(dispatcher, 12, 64, input64, 4.0, parallel64, blocks, &options, &report) ==
          PERNIX_STATUS_OK);
    CHECK(memcmp(sequential64, parallel64, sizeof(sequential64)) == 0);
    CHECK(memcmp(sequential, sequential64, sizeof(sequential)) == 0);
    CHECK(pernix_decompress_blocks_f64_ex(dispatcher, 12, 64, parallel64, 0.25, output64, blocks, true, &options, &report) ==
          PERNIX_STATUS_OK);
    for (int i = 0; i < count; ++i) CHECK(output64[i] == (double)output[i]);
    pernix_dispatcher_destroy(dispatcher);

    if (pernix_openmp_available() && pernix_dispatcher_create(PERNIX_BACKEND_X86_AVX2, &dispatcher) == PERNIX_STATUS_OK) {
        float avx_input[512] = {0};
        u8 guarded[96];
        memset(guarded, 0xa5, sizeof(guarded));
        options.policy = PERNIX_EXECUTION_OPENMP;
        options.flags = PERNIX_EXECUTION_FORCE_PARALLEL;
        CHECK(pernix_compress_blocks_f32_ex(dispatcher, 1, 64, avx_input, 1.0f, guarded, 1, &options, &report) ==
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        for (size_t i = 0; i < sizeof(guarded); ++i) CHECK(guarded[i] == 0xa5);
        pernix_dispatcher_destroy(dispatcher);
    }
    return 0;
}
