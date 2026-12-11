#ifndef PERNIX_H
#define PERNIX_H

#include <pernix/compat.h>

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum pernix_status {  // NOLINT(cppcoreguidelines-use-enum-class, modernize-use-using)
    PERNIX_STATUS_OK                         = 0,
    PERNIX_STATUS_INVALID_ARGUMENT           = -1,
    PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH      = -2,
    PERNIX_STATUS_UNSUPPORTED_BACKEND        = -3,
    PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE     = -4,
    PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION = -5,
    PERNIX_STATUS_OUT_OF_MEMORY              = -6,
} pernix_status;

typedef enum pernix_backend {  // NOLINT(cppcoreguidelines-use-enum-class, modernize-use-using)
    PERNIX_BACKEND_AUTO            = 0,
    PERNIX_BACKEND_FALLBACK        = 1,
    PERNIX_BACKEND_X86_AVX2        = 2,
    PERNIX_BACKEND_X86_BMI2        = 3,
    PERNIX_BACKEND_X86_AVX512_VBMI = 4,
    PERNIX_BACKEND_ARM64_NEON      = 5,
    PERNIX_BACKEND_ARM64_SVE       = 6,
    PERNIX_BACKEND_FALLBACK_STDPAR = 7,
} pernix_backend;

typedef struct pernix_dispatcher pernix_dispatcher;

typedef enum pernix_execution_policy {
    PERNIX_EXECUTION_SEQUENTIAL = 0,
    PERNIX_EXECUTION_OPENMP = 1,
} pernix_execution_policy;

enum { PERNIX_EXECUTION_FORCE_PARALLEL = 1U };
typedef enum pernix_execution_fallback_reason {
    PERNIX_EXECUTION_FALLBACK_NONE = 0,
    PERNIX_EXECUTION_FALLBACK_EMPTY = 1,
    PERNIX_EXECUTION_FALLBACK_THRESHOLD = 2,
    PERNIX_EXECUTION_FALLBACK_NESTED = 3,
} pernix_execution_fallback_reason;
typedef struct pernix_execution_options {
    /* Set struct_size to sizeof(pernix_execution_options). */
    u32 struct_size;
    pernix_execution_policy policy;
    /* Zero uses the runtime default; positive values are bounded by available resources. */
    u32 threads;
    u32 flags;
    /* Logical work threshold per worker; zero disables fallback by size. */
    size_t min_bytes_per_thread;
} pernix_execution_options;

typedef struct pernix_execution_report {
    /* Set struct_size to sizeof(pernix_execution_report). */
    u32 struct_size;
    u32 effective_policy;
    u32 fallback_reason;
    u32 requested_threads;
    u32 actual_threads;
} pernix_execution_report;

PERNIX_API bool pernix_openmp_available(void);

/* Resolve the requested backend once. Destroy a successful handle when it is no longer needed. */
PERNIX_API pernix_status pernix_dispatcher_create(pernix_backend backend, pernix_dispatcher** dispatcher);

PERNIX_API void pernix_dispatcher_destroy(pernix_dispatcher* dispatcher);

PERNIX_API pernix_status pernix_dispatcher_backend(const pernix_dispatcher* dispatcher, pernix_backend* backend);

PERNIX_API u8 pernix_min_bit_width(void);

PERNIX_API u8 pernix_max_bit_width(void);

PERNIX_API bool pernix_is_valid_bit_width(u8 bit_width);

PERNIX_API bool pernix_is_valid_block_size(u32 block_size);

PERNIX_API u32 pernix_compressed_block_size(void);

PERNIX_API u32 pernix_elements_per_block(u8 bit_width);

PERNIX_API const char* pernix_status_string(pernix_status status);

/* Computes the forward decompression scale from bmax and bit width. */
PERNIX_API pernix_status pernix_decompression_scale_f32(float bmax, u8 bit_width, float* scale);

/* Computes the forward decompression scale from bmax and bit width. */
PERNIX_API pernix_status pernix_decompression_scale_f64(double bmax, u8 bit_width, double* scale);

/* Computes 1 / scale for the compression API from a valid forward scale. */
PERNIX_API pernix_status pernix_inverse_scale_f32(float scale, float* inverse_scale);

/* Computes 1 / scale for the compression API from a valid forward scale. */
PERNIX_API pernix_status pernix_inverse_scale_f64(double scale, double* inverse_scale);

/* Computes the inverse compression scale directly from bmax and bit width. */
PERNIX_API pernix_status pernix_compression_scale_f32(float bmax, u8 bit_width, float* inverse_scale);

/* Computes the inverse compression scale directly from bmax and bit width. */
PERNIX_API pernix_status pernix_compression_scale_f64(double bmax, u8 bit_width, double* inverse_scale);

/* Compression and decompression calls use the backend stored in the dispatcher handle. */
PERNIX_API pernix_status pernix_compress_block_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                   float inverse_scale, void* output);

PERNIX_API pernix_status pernix_compress_blocks_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                    float inverse_scale, void* output, u32 blocks);

PERNIX_API pernix_status pernix_decompress_block_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                     float scale, void* output, bool sign_values);

PERNIX_API pernix_status pernix_decompress_blocks_f32(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                      float scale, void* output, u32 blocks, bool sign_values);

PERNIX_API pernix_status pernix_compress_block_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                   double inverse_scale, void* output);

PERNIX_API pernix_status pernix_compress_blocks_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                    double inverse_scale, void* output, u32 blocks);

PERNIX_API pernix_status pernix_decompress_block_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                     double scale, void* output, bool sign_values);

PERNIX_API pernix_status pernix_decompress_blocks_f64(const pernix_dispatcher* dispatcher, u8 bit_width, u32 block_size, const void* input,
                                                      double scale, void* output, u32 blocks, bool sign_values);

PERNIX_API pernix_status pernix_compress_blocks_f32_ex(const pernix_dispatcher*, u8, u32, const void*, float, void*, u32,
                                                        const pernix_execution_options*, pernix_execution_report*);
PERNIX_API pernix_status pernix_compress_blocks_f64_ex(const pernix_dispatcher*, u8, u32, const void*, double, void*, u32,
                                                        const pernix_execution_options*, pernix_execution_report*);
PERNIX_API pernix_status pernix_decompress_blocks_f32_ex(const pernix_dispatcher*, u8, u32, const void*, float, void*, u32, bool,
                                                          const pernix_execution_options*, pernix_execution_report*);
PERNIX_API pernix_status pernix_decompress_blocks_f64_ex(const pernix_dispatcher*, u8, u32, const void*, double, void*, u32, bool,
                                                          const pernix_execution_options*, pernix_execution_report*);

#ifdef __cplusplus
}
#endif

#endif  // PERNIX_H
