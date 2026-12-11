#ifndef PERNIX_HPP
#define PERNIX_HPP

#include <pernix/backend.hpp>
#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>
#include <pernix/detail/api.hpp>
#include <pernix/detail/validation.hpp>
#include <pernix/operations.hpp>
#include <pernix/pipeline.hpp>

#include <span>
#include <type_traits>
#include <utility>

namespace pernix {
using Status = pernix_status;

constexpr u8 min_bit_width() {
    return detail::min_bit_width;
}

constexpr u8 max_bit_width() {
    return detail::max_bit_width;
}

constexpr bool is_valid_bit_width(const u8 bit_width) {
    return detail::is_valid_bit_width(bit_width);
}

constexpr bool is_valid_block_size(const u32 block_size) {
    return detail::is_valid_block_size(block_size);
}

constexpr u32 compressed_block_size() {
    return detail::fixed_block_size;
}

constexpr u32 elements_per_block(const u8 bit_width) {
    return detail::elements_per_block(bit_width);
}

template <typename FloatT>
__always_inline Status decompression_scale_from_bmax(const FloatT bmax, const u8 bit_width, FloatT& scale) {
    return detail::scale_from_bmax(bmax, bit_width, &scale);
}

template <typename FloatT>
__always_inline Status inverse_scale(const FloatT scale, FloatT& inverse_scale_value) {
    return detail::inverse_scale(scale, &inverse_scale_value);
}

template <typename FloatT>
__always_inline Status compression_scale_from_bmax(const FloatT bmax, const u8 bit_width, FloatT& inverse_scale_value) {
    return detail::compression_scale_from_bmax(bmax, bit_width, &inverse_scale_value);
}

__always_inline const char* status_string(const Status status) {
    return detail::status_string(status);
}

class Dispatcher {
public:
    Dispatcher() = default;

    Dispatcher(const Dispatcher&)            = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;

    Dispatcher(Dispatcher&& other) noexcept
        : backend_(std::exchange(other.backend_, Backend::Auto)), requested_(std::exchange(other.requested_, Backend::Auto)),
          configured_(std::exchange(other.configured_, false))
#if defined(PERNIX_USE_COMPILED_LIB)
          ,
          handle_(std::exchange(other.handle_, nullptr))
#endif
    {
    }

    Dispatcher& operator=(Dispatcher&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        release();
        backend_    = std::exchange(other.backend_, Backend::Auto);
        requested_  = std::exchange(other.requested_, Backend::Auto);
        configured_ = std::exchange(other.configured_, false);
#if defined(PERNIX_USE_COMPILED_LIB)
        handle_ = std::exchange(other.handle_, nullptr);
#endif
        return *this;
    }

    ~Dispatcher() { release(); }

    static Status create(const Backend requested, Dispatcher& output) noexcept {
        Dispatcher configured;
        configured.requested_ = requested;
#if defined(PERNIX_USE_COMPILED_LIB)
        Status status = pernix_dispatcher_create(static_cast<pernix_backend>(requested), &configured.handle_);
        if (status != PERNIX_STATUS_OK) {
            return status;
        }
        pernix_backend resolved = PERNIX_BACKEND_AUTO;
        status                  = pernix_dispatcher_backend(configured.handle_, &resolved);
        if (status != PERNIX_STATUS_OK) {
            return status;
        }
        configured.backend_ = static_cast<Backend>(resolved);
#else
        Backend resolved    = Backend::Fallback;
        const Status status = internal::resolve_backend(requested, &resolved);
        if (status != PERNIX_STATUS_OK) {
            return status;
        }
        configured.backend_ = resolved;
#endif
        configured.configured_ = true;
        output                 = std::move(configured);
        return PERNIX_STATUS_OK;
    }

    Backend backend() const noexcept { return configured_ ? backend_ : Backend::Auto; }

    bool configured() const noexcept { return configured_; }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status compress_block(const u8 bit_width, const u32 block_size, const std::span<const FloatT> input, const FloatT inverse_scale,
                          const std::span<u8> output) const {
        if (!configured_) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (const Status status = detail::validate_compress_spans(bit_width, block_size, input, output, 1); status != PERNIX_STATUS_OK) {
            return status;
        }
        if constexpr (std::is_same_v<FloatT, f32>) {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_compress_block_f32(handle_, bit_width, block_size, input.data(), inverse_scale, output.data());
#else
            return detail::compress_block(operation_backend(), bit_width, block_size, input.data(), inverse_scale, output.data());
#endif
        } else {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_compress_block_f64(handle_, bit_width, block_size, input.data(), inverse_scale, output.data());
#else
            return detail::compress_block(operation_backend(), bit_width, block_size, input.data(), inverse_scale, output.data());
#endif
        }
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status decompress_block(const u8 bit_width, const u32 block_size, const std::span<const u8> input, const FloatT scale,
                            const std::span<FloatT> output, const bool sign_values = true) const {
        if (!configured_) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (const Status status = detail::validate_decompress_spans(bit_width, block_size, input, output, 1); status != PERNIX_STATUS_OK) {
            return status;
        }
        if constexpr (std::is_same_v<FloatT, f32>) {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_decompress_block_f32(handle_, bit_width, block_size, input.data(), scale, output.data(), sign_values);
#else
            return detail::decompress_block(operation_backend(), bit_width, block_size, input.data(), scale, output.data(), sign_values);
#endif
        } else {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_decompress_block_f64(handle_, bit_width, block_size, input.data(), scale, output.data(), sign_values);
#else
            return detail::decompress_block(operation_backend(), bit_width, block_size, input.data(), scale, output.data(), sign_values);
#endif
        }
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status compress_blocks(const u8 bit_width, const u32 block_size, const std::span<const FloatT> input, const FloatT inverse_scale,
                           const std::span<u8> output, const u32 blocks) const {
        if (!configured_) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (const Status status = detail::validate_compress_spans(bit_width, block_size, input, output, blocks);
            status != PERNIX_STATUS_OK) {
            return status;
        }
        if constexpr (std::is_same_v<FloatT, f32>) {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_compress_blocks_f32(handle_, bit_width, block_size, input.data(), inverse_scale, output.data(), blocks);
#else
            return detail::compress_blocks(operation_backend(), bit_width, block_size, input.data(), inverse_scale, output.data(), blocks);
#endif
        } else {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_compress_blocks_f64(handle_, bit_width, block_size, input.data(), inverse_scale, output.data(), blocks);
#else
            return detail::compress_blocks(operation_backend(), bit_width, block_size, input.data(), inverse_scale, output.data(), blocks);
#endif
        }
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status decompress_blocks(const u8 bit_width, const u32 block_size, const std::span<const u8> input, const FloatT scale,
                             const std::span<FloatT> output, const u32 blocks, const bool sign_values = true) const {
        if (!configured_) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (const Status status = detail::validate_decompress_spans(bit_width, block_size, input, output, blocks);
            status != PERNIX_STATUS_OK) {
            return status;
        }
        if constexpr (std::is_same_v<FloatT, f32>) {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_decompress_blocks_f32(handle_, bit_width, block_size, input.data(), scale, output.data(), blocks, sign_values);
#else
            return detail::decompress_blocks(operation_backend(), bit_width, block_size, input.data(), scale, output.data(), blocks, sign_values);
#endif
        } else {
#if defined(PERNIX_USE_COMPILED_LIB)
            return pernix_decompress_blocks_f64(handle_, bit_width, block_size, input.data(), scale, output.data(), blocks, sign_values);
#else
            return detail::decompress_blocks(operation_backend(), bit_width, block_size, input.data(), scale, output.data(), blocks, sign_values);
#endif
        }
    }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status compress_blocks(const u8 bit_width, const u32 block_size, const std::span<const FloatT> input, const FloatT inverse_scale,
                           const std::span<u8> output, const u32 blocks, const Policy policy, execution::Report* report = nullptr) const {
        if (!configured_) return PERNIX_STATUS_INVALID_ARGUMENT;
        return detail::execute_compress_blocks(operation_backend(), bit_width, block_size, input, inverse_scale, output, blocks, policy, report);
    }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status decompress_blocks(const u8 bit_width, const u32 block_size, const std::span<const u8> input, const FloatT scale,
                             const std::span<FloatT> output, const u32 blocks, const bool sign_values, const Policy policy,
                             execution::Report* report = nullptr) const {
        if (!configured_) return PERNIX_STATUS_INVALID_ARGUMENT;
        return detail::execute_decompress_blocks(operation_backend(), bit_width, block_size, input, scale, output, blocks, sign_values,
                                                 policy, report);
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status compress_block(const u8 bit_width, const std::span<const FloatT> input, const FloatT inverse_scale,
                          const std::span<u8> output) const {
        return compress_block(bit_width, detail::fixed_block_size, input, inverse_scale, output);
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status decompress_block(const u8 bit_width, const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                            const bool sign_values = true) const {
        return decompress_block(bit_width, detail::fixed_block_size, input, scale, output, sign_values);
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status compress_blocks(const u8 bit_width, const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                           const u32 blocks) const {
        return compress_blocks(bit_width, detail::fixed_block_size, input, inverse_scale, output, blocks);
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    Status decompress_blocks(const u8 bit_width, const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                             const u32 blocks, const bool sign_values = true) const {
        return decompress_blocks(bit_width, detail::fixed_block_size, input, scale, output, blocks, sign_values);
    }

private:
    Backend operation_backend() const noexcept { return requested_ == Backend::Auto ? Backend::Auto : backend_; }

    void release() noexcept {
#if defined(PERNIX_USE_COMPILED_LIB)
        pernix_dispatcher_destroy(handle_);
        handle_ = nullptr;
#endif
    }

    Backend backend_ = Backend::Auto;
    Backend requested_ = Backend::Auto;
    bool configured_ = false;
#if defined(PERNIX_USE_COMPILED_LIB)
    pernix_dispatcher* handle_ = nullptr;
#endif
};
}  // namespace pernix

#endif  // PERNIX_HPP
