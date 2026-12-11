#include <pernix/detail/api.hpp>

#include <new>
#include <limits>

struct pernix_dispatcher {
    pernix::Backend backend;
    pernix::Backend requested;

    pernix::Backend operation_backend() const noexcept {
        return requested == pernix::Backend::Auto ? pernix::Backend::Auto : backend;
    }
};

namespace {
template <typename FloatT, bool Compress>
pernix_status execute_c_batch(const pernix_dispatcher* dispatcher, const u8 bits, const u32 block_size, const void* input,
                              const FloatT scale, void* output, const u32 blocks, const bool sign_values,
                              const pernix_execution_options* options, pernix_execution_report* output_report) noexcept {
    try {
        if (!dispatcher || !input || !output || !options || options->struct_size < sizeof(*options) ||
            (output_report && output_report->struct_size < sizeof(*output_report)) ||
            options->threads > static_cast<u32>(std::numeric_limits<int>::max()) ||
            (options->flags & ~static_cast<u32>(PERNIX_EXECUTION_FORCE_PARALLEL)) != 0 ||
            (options->policy != PERNIX_EXECUTION_SEQUENTIAL && options->policy != PERNIX_EXECUTION_OPENMP))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!pernix::detail::is_valid_bit_width(bits)) return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
        if (!pernix::detail::is_valid_block_size(block_size)) return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
        usize values = 0, bytes = 0;
        if (blocks == 0 || !pernix::detail::checked_batch_sizes(block_size, pernix::detail::elements_per_block(bits, block_size),
                                                                blocks, values, bytes)) return PERNIX_STATUS_INVALID_ARGUMENT;
        pernix::execution::Report report;
        auto run = [&](const auto policy) {
            if constexpr (Compress) {
                return pernix::detail::execute_compress_blocks(dispatcher->operation_backend(), bits, block_size,
                    std::span<const FloatT>(static_cast<const FloatT*>(input), values), scale,
                    std::span<u8>(static_cast<u8*>(output), bytes), blocks, policy, &report);
            } else {
                return pernix::detail::execute_decompress_blocks(dispatcher->operation_backend(), bits, block_size,
                    std::span<const u8>(static_cast<const u8*>(input), bytes), scale,
                    std::span<FloatT>(static_cast<FloatT*>(output), values), blocks, sign_values, policy, &report);
            }
        };
        const auto status = options->policy == PERNIX_EXECUTION_SEQUENTIAL
            ? run(pernix::execution::Sequential{})
            : run(pernix::execution::OpenMP{options->threads, options->min_bytes_per_thread,
                                             (options->flags & PERNIX_EXECUTION_FORCE_PARALLEL) != 0});
        if (output_report) {
            output_report->effective_policy = static_cast<u32>(report.effective);
            output_report->fallback_reason = static_cast<u32>(report.fallback);
            output_report->requested_threads = report.requested_threads;
            output_report->actual_threads = report.actual_threads;
        }
        return status;
    } catch (const std::bad_alloc&) {
        return PERNIX_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
}
}  // namespace

extern "C" {
bool pernix_openmp_available(void) { return pernix::execution::openmp_available(); }
u8 pernix_min_bit_width(void) {
    return pernix::detail::min_bit_width;
}

u8 pernix_max_bit_width(void) {
    return pernix::detail::max_bit_width;
}

bool pernix_is_valid_bit_width(u8 bit_width) {
    return pernix::detail::is_valid_bit_width(bit_width);
}

bool pernix_is_valid_block_size(u32 block_size) {
    return pernix::detail::is_valid_block_size(block_size);
}

u32 pernix_compressed_block_size(void) {
    return pernix::detail::fixed_block_size;
}

u32 pernix_elements_per_block(u8 bit_width) {
    return pernix::detail::elements_per_block(bit_width);
}

const char* pernix_status_string(pernix_status status) {
    return pernix::detail::status_string(status);
}

pernix_status pernix_decompression_scale_f32(float bmax, u8 bit_width, float* scale) {
    return pernix::detail::scale_from_bmax(bmax, bit_width, scale);
}

pernix_status pernix_decompression_scale_f64(double bmax, u8 bit_width, double* scale) {
    return pernix::detail::scale_from_bmax(bmax, bit_width, scale);
}

pernix_status pernix_inverse_scale_f32(float scale, float* inverse_scale) {
    return pernix::detail::inverse_scale(scale, inverse_scale);
}

pernix_status pernix_inverse_scale_f64(double scale, double* inverse_scale) {
    return pernix::detail::inverse_scale(scale, inverse_scale);
}

pernix_status pernix_compression_scale_f32(float bmax, u8 bit_width, float* inverse_scale) {
    return pernix::detail::compression_scale_from_bmax(bmax, bit_width, inverse_scale);
}

pernix_status pernix_compression_scale_f64(double bmax, u8 bit_width, double* inverse_scale) {
    return pernix::detail::compression_scale_from_bmax(bmax, bit_width, inverse_scale);
}

pernix_status pernix_dispatcher_create(pernix_backend backend, pernix_dispatcher** dispatcher) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    *dispatcher = nullptr;

    const int requested_value = static_cast<int>(backend);
    if (requested_value < PERNIX_BACKEND_AUTO || requested_value > PERNIX_BACKEND_FALLBACK_STDPAR) {
        return PERNIX_STATUS_UNSUPPORTED_BACKEND;
    }

    pernix::Backend resolved   = pernix::Backend::Fallback;
    const pernix_status status = pernix::internal::resolve_backend(static_cast<pernix::Backend>(backend), &resolved);
    if (status != PERNIX_STATUS_OK) {
        return status;
    }

    auto* created = new (std::nothrow) pernix_dispatcher{resolved, static_cast<pernix::Backend>(backend)};
    if (created == nullptr) {
        return PERNIX_STATUS_OUT_OF_MEMORY;
    }
    *dispatcher = created;
    return PERNIX_STATUS_OK;
}

void pernix_dispatcher_destroy(pernix_dispatcher* dispatcher) {
    delete dispatcher;
}

pernix_status pernix_dispatcher_backend(const pernix_dispatcher* dispatcher, pernix_backend* backend) {
    if (dispatcher == nullptr || backend == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    *backend = static_cast<pernix_backend>(dispatcher->backend);
    return PERNIX_STATUS_OK;
}

pernix_status pernix_compress_block_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input, float scale,
                                        void* output) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::compress_block(dispatcher->operation_backend(), bit_width, block_size, input, scale, output);
}

pernix_status pernix_compress_blocks_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input, float scale,
                                         void* output, u32 blocks) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::compress_blocks(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, blocks);
}

pernix_status pernix_decompress_block_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input, float scale,
                                          void* output, bool sign_values) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::decompress_block(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, sign_values);
}

pernix_status pernix_decompress_blocks_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                           float scale, void* output, u32 blocks, bool sign_values) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::decompress_blocks(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, blocks, sign_values);
}

pernix_status pernix_compress_block_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input, double scale,
                                        void* output) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::compress_block(dispatcher->operation_backend(), bit_width, block_size, input, scale, output);
}

pernix_status pernix_compress_blocks_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input, double scale,
                                         void* output, u32 blocks) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::compress_blocks(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, blocks);
}

pernix_status pernix_decompress_block_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                          double scale, void* output, bool sign_values) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::decompress_block(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, sign_values);
}

pernix_status pernix_decompress_blocks_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                           double scale, void* output, u32 blocks, bool sign_values) {
    if (dispatcher == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return pernix::detail::decompress_blocks(dispatcher->operation_backend(), bit_width, block_size, input, scale, output, blocks, sign_values);
}

pernix_status pernix_compress_blocks_f32_ex(const pernix_dispatcher* d, u8 w, u32 b, const void* i, float s, void* o, u32 n,
                                            const pernix_execution_options* p, pernix_execution_report* r) {
    return execute_c_batch<float, true>(d, w, b, i, s, o, n, true, p, r);
}
pernix_status pernix_compress_blocks_f64_ex(const pernix_dispatcher* d, u8 w, u32 b, const void* i, double s, void* o, u32 n,
                                            const pernix_execution_options* p, pernix_execution_report* r) {
    return execute_c_batch<double, true>(d, w, b, i, s, o, n, true, p, r);
}
pernix_status pernix_decompress_blocks_f32_ex(const pernix_dispatcher* d, u8 w, u32 b, const void* i, float s, void* o, u32 n,
                                              bool sign, const pernix_execution_options* p, pernix_execution_report* r) {
    return execute_c_batch<float, false>(d, w, b, i, s, o, n, sign, p, r);
}
pernix_status pernix_decompress_blocks_f64_ex(const pernix_dispatcher* d, u8 w, u32 b, const void* i, double s, void* o, u32 n,
                                              bool sign, const pernix_execution_options* p, pernix_execution_report* r) {
    return execute_c_batch<double, false>(d, w, b, i, s, o, n, sign, p, r);
}
}
