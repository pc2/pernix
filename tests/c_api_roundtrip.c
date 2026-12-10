#include <pernix/pernix.h>

int main(void) {
    enum {
        bit_width  = 16,
        block_size = 64,
        elements   = (block_size * 8) / bit_width
    };

    if (pernix_min_bit_width() != 1 || pernix_max_bit_width() != 32) {
        return 1;
    }
    if (!pernix_is_valid_bit_width(bit_width) || !pernix_is_valid_bit_width(32) || pernix_is_valid_bit_width(33)) {
        return 1;
    }
    if (pernix_compressed_block_size() != 64 || pernix_elements_per_block(bit_width) != elements) {
        return 1;
    }

    float input[elements];
    float restored[elements];
    u8 compressed[block_size];
    float bmax = 0.0f;

    for (int i = 0; i < elements; ++i) {
        input[i]              = ((float)i - 16.0f) * 0.125f;
        const float magnitude = input[i] < 0.0f ? -input[i] : input[i];
        bmax                  = bmax < magnitude ? magnitude : bmax;
    }

    float scale = 0.0f;
    if (pernix_decompression_scale_f32(bmax, bit_width, &scale) != PERNIX_STATUS_OK) {
        return 1;
    }

    pernix_dispatcher* dispatcher = 0;
    if (pernix_dispatcher_create(PERNIX_BACKEND_FALLBACK, &dispatcher) != PERNIX_STATUS_OK) {
        return 1;
    }

    pernix_status status = pernix_compress_block_f32(dispatcher, bit_width, block_size, input, 1.0f / scale, compressed);
    if (status != PERNIX_STATUS_OK) {
        pernix_dispatcher_destroy(dispatcher);
        return 1;
    }

    status = pernix_decompress_block_f32(dispatcher, bit_width, block_size, compressed, scale, restored, true);
    if (status != PERNIX_STATUS_OK) {
        pernix_dispatcher_destroy(dispatcher);
        return 2;
    }
    pernix_dispatcher_destroy(dispatcher);

    for (int i = 0; i < elements; ++i) {
        const float diff  = restored[i] - input[i];
        const float error = diff < 0.0f ? -diff : diff;
        if (error > scale) {
            return 3;
        }
    }

    return 0;
}
