#ifndef PERNIX_DETAIL_API_HPP
#define PERNIX_DETAIL_API_HPP

#include <pernix/backend.hpp>
#include <pernix/detail/batch_sizes.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/detail/validation.hpp>
#include <pernix/dispatch/select.h>

#include <cmath>
#include <limits>
#include <type_traits>

namespace pernix::detail {
template <typename ScaleType>
constexpr ScaleType quantization_levels(const u8 bit_width) {
    return bit_width == 1 ? ScaleType{1} : static_cast<ScaleType>((1U << (bit_width - 1U)) - 1U);
}

template <typename ScaleType>
inline pernix_status scale_from_bmax(const ScaleType bmax, const u8 bit_width, ScaleType* scale) {
    if (scale == nullptr || !is_valid_bit_width(bit_width) || !std::isfinite(bmax) || bmax < ScaleType{0}) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    if (bmax <= ScaleType{0}) {
        *scale = std::numeric_limits<ScaleType>::epsilon();
    } else {
        *scale = bmax / quantization_levels<ScaleType>(bit_width);
    }
    return is_valid_scale(*scale) ? PERNIX_STATUS_OK : PERNIX_STATUS_INVALID_ARGUMENT;
}

template <typename ScaleType>
inline pernix_status inverse_scale(const ScaleType scale, ScaleType* inverse_scale_value) {
    if (inverse_scale_value == nullptr || !is_valid_scale(scale)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    const ScaleType reciprocal = ScaleType{1} / scale;
    if (!is_valid_scale(reciprocal)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    *inverse_scale_value = reciprocal;
    return PERNIX_STATUS_OK;
}

template <typename ScaleType>
inline pernix_status compression_scale_from_bmax(const ScaleType bmax, const u8 bit_width, ScaleType* inverse_scale_value) {
    ScaleType scale   = ScaleType{0};
    const auto status = scale_from_bmax(bmax, bit_width, &scale);
    if (status != PERNIX_STATUS_OK) {
        return status;
    }
    return inverse_scale(scale, inverse_scale_value);
}

inline const char* status_string(const pernix_status status) {
    switch (status) {
        case PERNIX_STATUS_OK:
            return "PERNIX_STATUS_OK";
        case PERNIX_STATUS_INVALID_ARGUMENT:
            return "PERNIX_STATUS_INVALID_ARGUMENT";
        case PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH:
            return "PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH";
        case PERNIX_STATUS_UNSUPPORTED_BACKEND:
            return "PERNIX_STATUS_UNSUPPORTED_BACKEND";
        case PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE:
            return "PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE";
        case PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION:
            return "PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION";
        case PERNIX_STATUS_OUT_OF_MEMORY:
            return "PERNIX_STATUS_OUT_OF_MEMORY";
        default:
            return "PERNIX_STATUS_UNKNOWN";
    }
}

template <typename ScaleType>
inline pernix_status compress_block(const Backend backend, const u8 bit_width, const u32 block_size, const void* input,
                                    const ScaleType scale, void* output) {
    if (input == nullptr || output == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (!is_valid_scale(scale)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    Backend selected_backend = Backend::Auto;
    const auto backend_status = pernix::internal::dispatch_registry::resolve_codec_backend(backend, true, bit_width, block_size,
                                                                                           &selected_backend);
    if (backend_status != PERNIX_STATUS_OK) {
        return backend_status;
    }
    const auto kernel = [&] {
        if constexpr (std::is_same_v<ScaleType, f32>) {
            return pernix::internal::select_compress_block_f32(selected_backend, bit_width, block_size);
        } else {
            return pernix::internal::select_compress_block_f64(selected_backend, bit_width, block_size);
        }
    }();
    if (!kernel) {
        return kernel.status;
    }

    return static_cast<pernix_status>(kernel.func(input, scale, output));
}

template <typename ScaleType>
inline pernix_status compress_blocks(const Backend backend, const u8 bit_width, const u32 block_size, const void* input,
                                     const ScaleType scale, void* output, const u32 blocks) {
    if (input == nullptr || output == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (blocks == 0) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (!is_valid_scale(scale)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    usize required_values = 0;
    usize required_bytes  = 0;
    if (is_valid_bit_width(bit_width) &&
        !checked_batch_sizes(block_size, elements_per_block(bit_width, block_size), blocks, required_values, required_bytes)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    Backend selected_backend = Backend::Auto;
    const auto backend_status = pernix::internal::dispatch_registry::resolve_codec_backend(backend, true, bit_width, block_size,
                                                                                           &selected_backend);
    if (backend_status != PERNIX_STATUS_OK) {
        return backend_status;
    }

    const auto kernel = [&] {
        if constexpr (std::is_same_v<ScaleType, f32>) {
            return pernix::internal::select_compress_blocks_f32(selected_backend, bit_width, block_size);
        } else {
            return pernix::internal::select_compress_blocks_f64(selected_backend, bit_width, block_size);
        }
    }();
    if (!kernel) {
        return kernel.status;
    }

    return static_cast<pernix_status>(kernel.func(input, scale, output, blocks));
}

template <typename ScaleType>
inline pernix_status decompress_block(const Backend backend, const u8 bit_width, const u32 block_size, const void* input,
                                      const ScaleType scale, void* output, const bool sign_values) {
    if (input == nullptr || output == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (!is_valid_scale(scale)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    Backend selected_backend = Backend::Auto;
    const auto backend_status = pernix::internal::dispatch_registry::resolve_codec_backend(backend, false, bit_width, block_size,
                                                                                           &selected_backend);
    if (backend_status != PERNIX_STATUS_OK) {
        return backend_status;
    }
    const auto kernel = [&] {
        if constexpr (std::is_same_v<ScaleType, f32>) {
            return pernix::internal::select_decompress_block_f32(selected_backend, bit_width, block_size, sign_values);
        } else {
            return pernix::internal::select_decompress_block_f64(selected_backend, bit_width, block_size, sign_values);
        }
    }();
    if (!kernel) {
        return kernel.status;
    }

    return static_cast<pernix_status>(kernel.func(input, scale, output));
}

template <typename ScaleType>
inline pernix_status decompress_blocks(const Backend backend, const u8 bit_width, const u32 block_size, const void* input,
                                       const ScaleType scale, void* output, const u32 blocks, const bool sign_values) {
    if (input == nullptr || output == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (blocks == 0) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (!is_valid_scale(scale)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    usize required_values = 0;
    usize required_bytes  = 0;
    if (is_valid_bit_width(bit_width) &&
        !checked_batch_sizes(block_size, elements_per_block(bit_width, block_size), blocks, required_values, required_bytes)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    Backend selected_backend = Backend::Auto;
    const auto backend_status = pernix::internal::dispatch_registry::resolve_codec_backend(backend, false, bit_width, block_size,
                                                                                           &selected_backend);
    if (backend_status != PERNIX_STATUS_OK) {
        return backend_status;
    }

    const auto kernel = [&] {
        if constexpr (std::is_same_v<ScaleType, f32>) {
            return pernix::internal::select_decompress_blocks_f32(selected_backend, bit_width, block_size, sign_values);
        } else {
            return pernix::internal::select_decompress_blocks_f64(selected_backend, bit_width, block_size, sign_values);
        }
    }();
    if (!kernel) {
        return kernel.status;
    }

    return static_cast<pernix_status>(kernel.func(input, scale, output, blocks));
}
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_API_HPP
