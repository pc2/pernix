#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include <gtest/gtest.h>
#include <validation/oracle.hpp>

#if defined(__linux__)
#include <unistd.h>

#include <sys/mman.h>
#endif

namespace {
using namespace pernix::internal::dispatch_registry;

constexpr const auto& kBlockSizes = pernix::detail::supported_block_sizes;

#if defined(__linux__)
class GuardedTailRegion {
public:
    explicit GuardedTailRegion(const std::size_t bytes) : bytes_(bytes) {
        const long page_result = ::sysconf(_SC_PAGESIZE);
        if (page_result <= 0)
            return;
        const auto page                  = static_cast<std::size_t>(page_result);
        const std::size_t writable_pages = (bytes + page - 1U) / page;
        mapping_bytes_                   = (writable_pages + 1U) * page;
        mapping_                         = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping_ == MAP_FAILED) {
            mapping_ = nullptr;
            return;
        }
        auto* const guard = static_cast<u8*>(mapping_) + writable_pages * page;
        if (::mprotect(guard, page, PROT_NONE) != 0) {
            static_cast<void>(::munmap(mapping_, mapping_bytes_));
            mapping_ = nullptr;
            return;
        }
        data_ = guard - bytes;
    }

    GuardedTailRegion(const GuardedTailRegion&)            = delete;
    GuardedTailRegion& operator=(const GuardedTailRegion&) = delete;

    ~GuardedTailRegion() {
        if (mapping_ != nullptr)
            static_cast<void>(::munmap(mapping_, mapping_bytes_));
    }

    explicit operator bool() const noexcept { return data_ != nullptr; }

    u8* data() noexcept { return data_; }

    std::size_t size() const noexcept { return bytes_; }

private:
    std::size_t bytes_         = 0;
    std::size_t mapping_bytes_ = 0;
    void* mapping_             = nullptr;
    u8* data_                  = nullptr;
};
#endif

template <typename FloatT>
FloatT pattern_value(const std::size_t index) {
    switch (index % 17U) {
        case 0:
            return FloatT{0};
        case 1:
            return std::numeric_limits<FloatT>::quiet_NaN();
        case 2:
            return std::numeric_limits<FloatT>::infinity();
        case 3:
            return -std::numeric_limits<FloatT>::infinity();
        case 4:
            return std::numeric_limits<FloatT>::max() / FloatT{4};
        case 5:
            return -std::numeric_limits<FloatT>::max() / FloatT{4};
        default: {
            const int centered = static_cast<int>((index * 37U + 11U) % 2049U) - 1024;
            return static_cast<FloatT>(centered) / FloatT{128};
        }
    }
}

template <typename FloatT>
void verify_fusion_matrix(const FusionBackendDescriptor& descriptor) {
    ASSERT_TRUE(descriptor.capabilities.compiled);
    ASSERT_TRUE(pernix::internal::dispatch_registry::fusion_backend_available(descriptor.backend));
    ASSERT_NE(descriptor.compress_f32, nullptr);
    ASSERT_NE(descriptor.compress_f64, nullptr);
    ASSERT_NE(descriptor.decompress_f32, nullptr);
    ASSERT_NE(descriptor.decompress_f64, nullptr);

    for (unsigned bits = 1; bits <= 32; ++bits) {
        for (const u32 block_bytes : kBlockSizes) {
            constexpr u32 blocks               = 3;
            const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
            const std::size_t value_count      = values_per_block * blocks;
            const std::size_t byte_count       = static_cast<std::size_t>(block_bytes) * blocks;
            SCOPED_TRACE(::testing::Message() << "backend=" << descriptor.name << " bits=" << bits << " block_bytes=" << block_bytes
                                              << " type=" << typeid(FloatT).name());

            std::vector<FloatT> input(value_count);
            for (std::size_t index = 0; index < input.size(); ++index)
                input[index] = pattern_value<FloatT>(index);
            constexpr u8 canary = 0xa5;
            std::vector<u8> expected_bytes(byte_count), actual_bytes(byte_count + 32U, canary);
            ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{4}, expected_bytes));

            pernix_status compress_status;
            if constexpr (std::is_same_v<FloatT, f32>) {
                compress_status =
                    descriptor.compress_f32(static_cast<u8>(bits), block_bytes, input.data(), FloatT{4}, actual_bytes.data(), blocks);
            } else {
                compress_status =
                    descriptor.compress_f64(static_cast<u8>(bits), block_bytes, input.data(), FloatT{4}, actual_bytes.data(), blocks);
            }
            ASSERT_EQ(compress_status, PERNIX_STATUS_OK);
            EXPECT_TRUE(std::equal(expected_bytes.begin(), expected_bytes.end(), actual_bytes.begin()));
            EXPECT_TRUE(std::all_of(actual_bytes.begin() + static_cast<std::ptrdiff_t>(byte_count), actual_bytes.end(),
                                    [](const u8 value) { return value == canary; }));

            for (const bool sign_values : {true, false}) {
                std::vector<FloatT> expected_values(value_count), actual_values(value_count);
                actual_values.resize(value_count + 16U, std::numeric_limits<FloatT>::lowest());
                ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected_bytes, bits, block_bytes, blocks, FloatT{0.25},
                                                                          sign_values, expected_values));
                pernix_status decompress_status;
                if constexpr (std::is_same_v<FloatT, f32>) {
                    decompress_status = descriptor.decompress_f32(static_cast<u8>(bits), block_bytes, expected_bytes.data(), FloatT{0.25},
                                                                  actual_values.data(), blocks, sign_values);
                } else {
                    decompress_status = descriptor.decompress_f64(static_cast<u8>(bits), block_bytes, expected_bytes.data(), FloatT{0.25},
                                                                  actual_values.data(), blocks, sign_values);
                }
                ASSERT_EQ(decompress_status, PERNIX_STATUS_OK);
                EXPECT_TRUE(std::equal(expected_values.begin(), expected_values.end(), actual_values.begin())) << "signed=" << sign_values;
                EXPECT_TRUE(std::all_of(actual_values.begin() + static_cast<std::ptrdiff_t>(value_count), actual_values.end(),
                                        [](const FloatT value) { return value == std::numeric_limits<FloatT>::lowest(); }))
                    << "signed=" << sign_values;
            }
        }
    }
}

template <typename FloatT>
void verify_fusion_rounding(const FusionBackendDescriptor& descriptor) {
    constexpr u8 bits            = 12;
    constexpr u32 block_bytes    = 64;
    constexpr std::size_t values = static_cast<std::size_t>(block_bytes) * 8U / bits;
    const std::array<int, 4> modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const int original = std::fegetround();
    ASSERT_NE(original, -1);

    struct RestoreRounding {
        int mode;

        ~RestoreRounding() { static_cast<void>(std::fesetround(mode)); }
    } restore{original};

    std::vector<FloatT> input(values);
    for (std::size_t index = 0; index < values; ++index) {
        const int base   = static_cast<int>((index * 29U + 7U) % 101U) - 50;
        const FloatT tie = index % 2U == 0U ? FloatT{0.5} : FloatT{-0.5};
        input[index]     = (static_cast<FloatT>(base) + tie) / FloatT{8};
    }
    for (const int mode : modes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        std::vector<u8> expected(block_bytes), actual(block_bytes);
        ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{8}, expected));
        pernix_status status;
        if constexpr (std::is_same_v<FloatT, f32>)
            status = descriptor.compress_f32(bits, block_bytes, input.data(), FloatT{8}, actual.data(), 1);
        else
            status = descriptor.compress_f64(bits, block_bytes, input.data(), FloatT{8}, actual.data(), 1);
        ASSERT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(actual, expected) << "rounding mode=" << mode;

        std::vector<FloatT> expected_output(values), actual_output(values);
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected, bits, block_bytes, 1, FloatT{0.125}, true, expected_output));
        if constexpr (std::is_same_v<FloatT, f32>)
            status = descriptor.decompress_f32(bits, block_bytes, expected.data(), FloatT{0.125}, actual_output.data(), 1, true);
        else
            status = descriptor.decompress_f64(bits, block_bytes, expected.data(), FloatT{0.125}, actual_output.data(), 1, true);
        ASSERT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(actual_output, expected_output) << "rounding mode=" << mode;
    }
}

struct CountingQuantizationPolicy {
    inline static unsigned calls      = 0;

    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(std::span<const FloatT> input, FloatT inverse_scale, std::span<pernix::detail::SignedQuantizedValue> output) {
        ++calls;
        return pernix::Quantizer<BackendTag, Bits, FloatT>::quantize(input, inverse_scale, output);
    }
};

using Avx2Bmi2Pipeline = pernix::Pipeline<pernix::backend::AVX2, 12, 64, f32, pernix::backend::AVX2, pernix::backend::BMI2,
                                          pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, pernix::backend::BMI2,
                                          pernix::backend::AVX2, pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;

using Avx512FVbmiPipeline = pernix::Pipeline<pernix::backend::AVX512F, 12, 64, f32, pernix::backend::AVX512F, pernix::backend::AVX512VBMI,
                                             pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, pernix::backend::AVX512VBMI,
                                             pernix::backend::AVX512F, pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;

using CustomPolicyPipeline = pernix::Pipeline<pernix::backend::Scalar, 12, 64, f32, pernix::backend::Scalar, pernix::backend::Scalar,
                                              CountingQuantizationPolicy, pernix::ScalarPackingPolicy, pernix::backend::Scalar,
                                              pernix::backend::Scalar, pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;

TEST(X86FusionTest, DescriptorsReportStagePairsAndExactFeatureRequirements) {
    const auto* avx2 = find_fusion_backend(FusionBackend::X86Avx2Avx2);
    const auto* bmi2 = find_fusion_backend(FusionBackend::X86Avx2Bmi2);
    const auto* vbmi = find_fusion_backend(FusionBackend::X86Avx512FVbmi);
    ASSERT_NE(avx2, nullptr);
    ASSERT_NE(bmi2, nullptr);
    ASSERT_NE(vbmi, nullptr);
    EXPECT_EQ(avx2->quantize_backend, StageBackend::X86Avx2);
    EXPECT_EQ(avx2->pack_backend, StageBackend::X86Avx2);
    EXPECT_EQ(avx2->unpack_backend, StageBackend::X86Avx2);
    EXPECT_EQ(avx2->dequantize_backend, StageBackend::X86Avx2);
    EXPECT_EQ(bmi2->quantize_backend, StageBackend::X86Avx2);
    EXPECT_EQ(bmi2->pack_backend, StageBackend::X86Bmi2);
    EXPECT_EQ(bmi2->unpack_backend, StageBackend::X86Bmi2);
    EXPECT_EQ(bmi2->dequantize_backend, StageBackend::X86Avx2);
    EXPECT_EQ(vbmi->capabilities.required_cpu_features, CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi);
    EXPECT_EQ(vbmi->quantize_backend, StageBackend::X86Avx512F);
    EXPECT_EQ(vbmi->pack_backend, StageBackend::X86Avx512VBMI);
    EXPECT_EQ(vbmi->unpack_backend, StageBackend::X86Avx512VBMI);
    EXPECT_EQ(vbmi->dequantize_backend, StageBackend::X86Avx512F);
    EXPECT_TRUE(avx2->capabilities.batch && avx2->capabilities.thread_safe);
    EXPECT_TRUE(bmi2->capabilities.batch && bmi2->capabilities.thread_safe);
    EXPECT_EQ(avx2->capabilities.min_bit_width, 1);
    EXPECT_EQ(avx2->capabilities.max_bit_width, 32);
    EXPECT_EQ(avx2->capabilities.block_size_mask, kSupportedBlockSizeMask);
}

TEST(X86FusionTest, Avx2Avx2MatchesOracleForEveryWidthBlockSizeTypeAndSignMode) {
    const auto* descriptor = find_fusion_backend(FusionBackend::X86Avx2Avx2);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend))
        GTEST_SKIP() << "AVX2 fusion is not compiled or CPU-supported";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(X86FusionTest, Avx2Bmi2MatchesOracleForEveryWidthBlockSizeTypeAndSignMode) {
    const auto* descriptor = find_fusion_backend(FusionBackend::X86Avx2Bmi2);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend))
        GTEST_SKIP() << "AVX2/BMI2 fusion is not compiled or CPU-supported";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(X86FusionTest, Avx512FVbmiMatchesOracleForEveryWidthBlockSizeTypeAndSignMode) {
    const auto* descriptor = find_fusion_backend(FusionBackend::X86Avx512FVbmi);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend))
        GTEST_SKIP() << "AVX-512F/VBMI fusion is not compiled or CPU-supported";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(X86FusionTest, FusedNumericalStagesRespectAllFloatingPointRoundingModes) {
    for (const auto backend : {FusionBackend::X86Avx2Avx2, FusionBackend::X86Avx2Bmi2, FusionBackend::X86Avx512FVbmi}) {
        const auto* descriptor = find_fusion_backend(backend);
        ASSERT_NE(descriptor, nullptr);
        if (!fusion_backend_available(backend))
            continue;
        verify_fusion_rounding<f32>(*descriptor);
        verify_fusion_rounding<f64>(*descriptor);
    }
}

TEST(X86FusionTest, Avx512PipelineReportsCpuFeatureFallbackOnNativeHost) {
    const auto* descriptor = find_fusion_backend(FusionBackend::X86Avx512FVbmi);
    ASSERT_NE(descriptor, nullptr);
    if (!descriptor->capabilities.compiled)
        GTEST_SKIP() << "AVX-512F/VBMI fusion was not compiled";

    constexpr std::size_t values = pernix::detail::BlockLayout<12, 64>::values;
    std::vector<f32> input(values, 0.25F);
    std::vector<u8> output(64);
    pernix::PipelineReport report{};
    const auto status = Avx512FVbmiPipeline::compress(input, 4.0F, output, pernix::PipelineStrategy::Fused, &report);
    if (pernix::internal::dispatch_registry::fusion_backend_available(FusionBackend::X86Avx512FVbmi)) {
        EXPECT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);
        EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);
    } else {
        EXPECT_EQ(status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
        EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::CpuFeaturesUnavailable);
    }
}

TEST(X86FusionTest, FusedKernelsRespectGuardPagesForUnalignedWidthTails) {
#if defined(__linux__)
    for (const auto backend : {FusionBackend::X86Avx2Avx2, FusionBackend::X86Avx2Bmi2, FusionBackend::X86Avx512FVbmi}) {
        const auto* descriptor = find_fusion_backend(backend);
        ASSERT_NE(descriptor, nullptr);
        if (!fusion_backend_available(backend))
            continue;
        for (const u8 bits : {u8{1}, u8{2}, u8{3}, u8{7}, u8{31}, u8{32}}) {
            for (const u32 block_bytes : kBlockSizes) {
                const std::size_t values = static_cast<std::size_t>(block_bytes) * 8U / bits;
                for (const bool use_double : {false, true}) {
                    const std::size_t value_bytes = values * (use_double ? sizeof(f64) : sizeof(f32));
                    GuardedTailRegion input(value_bytes);
                    GuardedTailRegion packed(block_bytes);
                    GuardedTailRegion decoded(value_bytes);
                    ASSERT_TRUE(input && packed && decoded);
                    if (use_double) {
                        auto* values_input  = reinterpret_cast<f64*>(input.data());
                        auto* values_output = reinterpret_cast<f64*>(decoded.data());
                        for (std::size_t index = 0; index < values; ++index)
                            values_input[index] = static_cast<f64>(static_cast<int>(index % 97U) - 48) / 16.0;
                        ASSERT_EQ(descriptor->compress_f64(bits, block_bytes, values_input, f64{8}, packed.data(), 1), PERNIX_STATUS_OK);
                        ASSERT_EQ(descriptor->decompress_f64(bits, block_bytes, packed.data(), f64{0.125}, values_output, 1, true),
                                  PERNIX_STATUS_OK);
                    } else {
                        auto* values_input  = reinterpret_cast<f32*>(input.data());
                        auto* values_output = reinterpret_cast<f32*>(decoded.data());
                        for (std::size_t index = 0; index < values; ++index)
                            values_input[index] = static_cast<f32>(static_cast<int>(index % 97U) - 48) / 16.0F;
                        ASSERT_EQ(descriptor->compress_f32(bits, block_bytes, values_input, f32{8}, packed.data(), 1), PERNIX_STATUS_OK);
                        ASSERT_EQ(descriptor->decompress_f32(bits, block_bytes, packed.data(), f32{0.125}, values_output, 1, true),
                                  PERNIX_STATUS_OK);
                    }
                }
            }
        }
    }
#else
    GTEST_SKIP() << "Linux guard pages unavailable";
#endif
}

TEST(X86FusionTest, PipelineReportsActualStrategyAndPreservesExecutionPolicies) {
    if (!fusion_backend_available(FusionBackend::X86Avx2Bmi2))
        GTEST_SKIP() << "AVX2/BMI2 fusion is not compiled or CPU-supported";

    constexpr u32 blocks         = 8;
    constexpr std::size_t values = pernix::detail::BlockLayout<12, 64>::values * blocks;
    std::vector<f32> input(values);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = pattern_value<f32>(index);
    std::vector<u8> expected(64U * blocks), packed(64U * blocks);
    ASSERT_EQ((pernix::Compressor<pernix::backend::Scalar, 12, 64, f32>::compress_blocks(input, 4.0F, expected, blocks)), PERNIX_STATUS_OK);

    pernix::PipelineReport report{};
    ASSERT_EQ(Avx2Bmi2Pipeline::compress_blocks(input, 4.0F, packed, blocks, pernix::PipelineStrategy::Fused,
                                                pernix::execution::Sequential{}, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected);
    EXPECT_EQ(report.requested, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);
    EXPECT_EQ(report.execution.effective, pernix::execution::EffectivePolicy::Sequential);
    EXPECT_EQ(report.execution.actual_threads, 1U);

    std::vector<f32> decoded(values), expected_decoded(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<f32>(expected, 12, 64, blocks, 0.25F, true, expected_decoded));
    ASSERT_EQ(Avx2Bmi2Pipeline::decompress_blocks(expected, 0.25F, decoded, blocks, true, pernix::PipelineStrategy::Fused,
                                                  pernix::execution::Sequential{}, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(decoded, expected_decoded);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);

    ASSERT_EQ(Avx2Bmi2Pipeline::compress_blocks(input, 4.0F, packed, blocks, pernix::PipelineStrategy::Staged, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);

    if (!pernix::execution::openmp_available())
        GTEST_SKIP() << "OpenMP production execution is disabled";

    pernix::execution::OpenMP openmp{};
    openmp.threads              = 2;
    openmp.min_bytes_per_thread = 0;
    openmp.force_parallel       = true;
    ASSERT_EQ(Avx2Bmi2Pipeline::compress_blocks(input, 4.0F, packed, blocks, pernix::PipelineStrategy::Fused, openmp, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.execution.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
    EXPECT_EQ(report.execution.actual_threads, 2U);
}

TEST(X86FusionTest, CustomPoliciesAndUnsupportedPairsFallBackToStaged) {
    constexpr u32 blocks         = 2;
    constexpr std::size_t values = pernix::detail::BlockLayout<12, 64>::values * blocks;
    std::vector<f32> input(values);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = pattern_value<f32>(index);
    std::vector<u8> expected(64U * blocks), actual(64U * blocks);
    ASSERT_EQ((pernix::Compressor<pernix::backend::Scalar, 12, 64, f32>::compress_blocks(input, 4.0F, expected, blocks)), PERNIX_STATUS_OK);

    CountingQuantizationPolicy::calls = 0;
    pernix::PipelineReport report{};
    ASSERT_EQ(CustomPolicyPipeline::compress_blocks(input, 4.0F, actual, blocks, pernix::PipelineStrategy::Fused,
                                                    pernix::execution::Sequential{}, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected);
    EXPECT_GT(CountingQuantizationPolicy::calls, 0U);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::CustomPolicy);

    CountingQuantizationPolicy::calls = 0;
    ASSERT_EQ(CustomPolicyPipeline::compress_blocks(input, 4.0F, actual, blocks, pernix::PipelineStrategy::Automatic,
                                                    pernix::execution::Sequential{}, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected);
    EXPECT_GT(CountingQuantizationPolicy::calls, 0U);
    EXPECT_EQ(report.requested, pernix::PipelineStrategy::Automatic);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);

    using ScalarPipeline = pernix::Pipeline<pernix::backend::Scalar, 12, 64, f32>;
    ASSERT_EQ(ScalarPipeline::compress_blocks(input, 4.0F, actual, blocks, pernix::PipelineStrategy::Fused, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::UnsupportedBackendCombination);
}

TEST(X86FusionTest, PipelineStrategyRetainsSpanAndScaleValidation) {
    constexpr std::size_t values = pernix::detail::BlockLayout<12, 64>::values;
    std::array<f32, values> input{};
    std::array<u8, 63> short_output{};
    EXPECT_EQ(Avx2Bmi2Pipeline::compress(input, 4.0F, short_output, pernix::PipelineStrategy::Fused), PERNIX_STATUS_INVALID_ARGUMENT);
    std::array<u8, 64> output{};
    EXPECT_EQ(Avx2Bmi2Pipeline::compress(input, 0.0F, output, pernix::PipelineStrategy::Fused), PERNIX_STATUS_INVALID_ARGUMENT);
    alignas(f32) std::array<std::byte, sizeof(f32) * values + 64> overlap{};
    const std::span<const f32> overlapping_input(reinterpret_cast<const f32*>(overlap.data()), values);
    const std::span<u8> overlapping_output(reinterpret_cast<u8*>(overlap.data()), 64);
    EXPECT_EQ(Avx2Bmi2Pipeline::compress(overlapping_input, 4.0F, overlapping_output, pernix::PipelineStrategy::Fused),
              PERNIX_STATUS_INVALID_ARGUMENT);
}
TEST(RuntimeFusionDispatcherTest, AutomaticResolutionReportsAndExecutesTheActualFusedImplementation) {
    pernix::FusedPipelineDispatcher automatic;
    const auto create_status = pernix::FusedPipelineDispatcher::create(pernix::FusedPipelineBackend::Automatic, automatic);
    if (create_status == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) {
        EXPECT_FALSE(automatic.configured());
        GTEST_SKIP() << "no complete modern fused implementation was compiled for this target";
    }
    ASSERT_EQ(create_status, PERNIX_STATUS_OK);
    EXPECT_TRUE(automatic.configured());
    EXPECT_NE(automatic.implementation_name().size(), 0U);

    const auto* expected_descriptor = static_cast<const FusionBackendDescriptor*>(nullptr);
    for (const auto& descriptor : registered_fusion_backends()) {
        if (fusion_backend_available(descriptor.backend) && descriptor.capabilities.compiled && descriptor.capabilities.batch &&
            descriptor.capabilities.thread_safe &&
            descriptor.capabilities.numerical_contract == NumericalContract::CanonicalModern &&
            descriptor.compress_f32 != nullptr && descriptor.compress_f64 != nullptr &&
            descriptor.decompress_f32 != nullptr && descriptor.decompress_f64 != nullptr) {
            expected_descriptor = &descriptor;
            break;
        }
    }
    ASSERT_NE(expected_descriptor, nullptr);
    EXPECT_EQ(automatic.implementation_name(), expected_descriptor->name);

    constexpr u8 bits = 12;
    constexpr u32 block_bytes = 64;
    const std::size_t values = pernix::detail::elements_per_block(bits, block_bytes);
    std::vector<f32> input(values);
    for (std::size_t i = 0; i < values; ++i) input[i] = static_cast<f32>(static_cast<int>(i % 31U) - 15) / 4.0F;
    std::vector<u8> expected(block_bytes), packed(block_bytes, 0xa5U);
    ASSERT_TRUE(pernix::validation::compress_oracle<f32>(input, bits, block_bytes, 4.0F, expected));
    pernix::FusedPipelineReport report{};
    ASSERT_EQ(automatic.compress_blocks(bits, block_bytes, std::span<const f32>(input), 4.0F,
                                         std::span<u8>(packed), 1, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected);
    EXPECT_EQ(report.requested_backend, pernix::FusedPipelineBackend::Automatic);
    EXPECT_EQ(report.actual_backend, automatic.backend());
    EXPECT_EQ(report.requested_strategy, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.actual_strategy, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);

    std::vector<f32> expected_decoded(values), actual_decoded(values);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<f32>(expected, bits, block_bytes, 1, 0.25F, true, expected_decoded));
    ASSERT_EQ(automatic.decompress_blocks(bits, block_bytes, std::span<const u8>(packed), 0.25F,
                                          std::span<f32>(actual_decoded), 1, true, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(actual_decoded, expected_decoded);
    EXPECT_EQ(report.actual_backend, automatic.backend());
}

TEST(RuntimeFusionDispatcherTest, ExplicitSelectionRejectsUnavailableAndInvalidBackends) {
    pernix::FusedPipelineDispatcher dispatcher;
    const auto invalid = static_cast<pernix::FusedPipelineBackend>(255);
    EXPECT_EQ(pernix::FusedPipelineDispatcher::create(invalid, dispatcher), PERNIX_STATUS_UNSUPPORTED_BACKEND);
    EXPECT_FALSE(dispatcher.configured());

    const auto* avx2 = find_fusion_backend(FusionBackend::X86Avx2Avx2);
    ASSERT_NE(avx2, nullptr);
    if (!avx2->capabilities.compiled || !fusion_backend_available(avx2->backend)) {
        GTEST_SKIP() << "AVX2 fused pipeline is not available on this host";
    }
    ASSERT_EQ(pernix::FusedPipelineDispatcher::create(pernix::FusedPipelineBackend::AVX2, dispatcher), PERNIX_STATUS_OK);
    EXPECT_EQ(dispatcher.backend(), pernix::FusedPipelineBackend::AVX2);
    EXPECT_EQ(dispatcher.implementation_name(), avx2->name);

    std::vector<f32> input(pernix::detail::elements_per_block(12, 64), 0.5F);
    std::vector<u8> output(64, 0xa5U);
    pernix::FusedPipelineReport report{};
    EXPECT_EQ(dispatcher.compress_blocks(0, 64, std::span<const f32>(input), 1.0F,
                                         std::span<u8>(output), 1, &report), PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH);
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](const u8 value) { return value == 0xa5U; }));
    EXPECT_EQ(report.actual_backend, pernix::FusedPipelineBackend::AVX2);
}

TEST(RuntimeFusionDispatcherTest, ExplicitUnavailableBackendDoesNotReplaceExistingSelection) {
    constexpr std::array choices{
        std::pair{FusionBackend::X86Avx2Avx2, pernix::FusedPipelineBackend::AVX2},
        std::pair{FusionBackend::X86Avx2Bmi2, pernix::FusedPipelineBackend::AVX2_BMI2},
        std::pair{FusionBackend::X86Avx512FVbmi, pernix::FusedPipelineBackend::AVX512F_VBMI},
        std::pair{FusionBackend::Arm64NeonNeon, pernix::FusedPipelineBackend::NEON},
        std::pair{FusionBackend::Arm64SveSve, pernix::FusedPipelineBackend::SVE},
        std::pair{FusionBackend::Arm64SveSve2, pernix::FusedPipelineBackend::SVE2},
    };
    pernix::FusedPipelineDispatcher selected;
    const auto automatic_status =
        pernix::FusedPipelineDispatcher::create(pernix::FusedPipelineBackend::Automatic, selected);
    if (automatic_status != PERNIX_STATUS_OK) GTEST_SKIP() << "no fused implementation is available on this host";
    const auto preserved_backend = selected.backend();

    for (const auto& [internal_backend, public_backend] : choices) {
        const auto* descriptor = find_fusion_backend(internal_backend);
        ASSERT_NE(descriptor, nullptr);
        if (descriptor->capabilities.compiled && fusion_backend_available(internal_backend)) continue;
        EXPECT_EQ(pernix::FusedPipelineDispatcher::create(public_backend, selected), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_TRUE(selected.configured());
        EXPECT_EQ(selected.backend(), preserved_backend);
        return;
    }
    GTEST_SKIP() << "all registered fusion backends are available; no unavailable request to exercise";
}

TEST(RuntimeFusionDispatcherTest, SyntheticCapabilitiesDoNotExecuteUnavailableInstructions) {
    const auto features_for_mask = [](const u32 mask) {
        pernix::internal::CpuFeatures features{};
        features.avx2 = (mask & CpuAvx2) != 0;
        features.bmi2 = (mask & CpuBmi2) != 0;
        features.avx512f = (mask & CpuAvx512F) != 0;
        features.avx512bw = (mask & CpuAvx512Bw) != 0;
        features.avx512vbmi = (mask & CpuAvx512Vbmi) != 0;
        features.neon = (mask & CpuNeon) != 0;
        features.sve = (mask & CpuSve) != 0;
        features.sve2 = (mask & CpuSve2) != 0;
        return features;
    };

    // Synthetic descriptors let us exercise feature filtering for targets not
    // compiled into this binary. The test only calls the pure capability
    // predicate and never invokes an architecture-specific function pointer.
    for (const auto& registered : registered_fusion_backends()) {
        auto descriptor = registered;
        descriptor.capabilities.compiled = true;
        const auto all_required = features_for_mask(descriptor.capabilities.required_cpu_features);
        EXPECT_TRUE(fusion_runtime_supported(descriptor, all_required)) << descriptor.name;

        for (u32 feature = 1U; feature != 0U; feature <<= 1U) {
            if ((descriptor.capabilities.required_cpu_features & feature) == 0) continue;
            const auto missing_one = features_for_mask(descriptor.capabilities.required_cpu_features & ~feature);
            EXPECT_FALSE(fusion_runtime_supported(descriptor, missing_one))
                << descriptor.name << " must reject a missing feature bit " << feature;
        }
    }
}

TEST(ImplementationRegistryTest, ModernFusionDescriptorsMatchTheirStageAndRuntimeRequirements) {
    constexpr std::array expected{
        std::tuple{FusionBackend::X86Avx2Avx2, StageBackend::X86Avx2, StageBackend::X86Avx2,
                   static_cast<u32>(CpuAvx2)},
        std::tuple{FusionBackend::X86Avx2Bmi2, StageBackend::X86Avx2, StageBackend::X86Bmi2,
                   static_cast<u32>(CpuAvx2 | CpuBmi2)},
        std::tuple{FusionBackend::X86Avx512FVbmi, StageBackend::X86Avx512F, StageBackend::X86Avx512VBMI,
                   static_cast<u32>(CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi)},
        std::tuple{FusionBackend::Arm64NeonNeon, StageBackend::Arm64Neon, StageBackend::Arm64Neon,
                   static_cast<u32>(CpuNeon)},
        std::tuple{FusionBackend::Arm64SveSve, StageBackend::Arm64Sve, StageBackend::Arm64Sve, static_cast<u32>(CpuSve)},
        std::tuple{FusionBackend::Arm64SveSve2, StageBackend::Arm64Sve, StageBackend::Arm64Sve2,
                   static_cast<u32>(CpuSve | CpuSve2)},
    };
    const auto descriptors = registered_fusion_backends();
    ASSERT_EQ(descriptors.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& [backend, numerical, integer, features] = expected[i];
        const auto& descriptor = descriptors[i];
        EXPECT_EQ(descriptor.backend, backend);
        EXPECT_EQ(descriptor.quantize_backend, numerical);
        EXPECT_EQ(descriptor.dequantize_backend, numerical);
        EXPECT_EQ(descriptor.pack_backend, integer);
        EXPECT_EQ(descriptor.unpack_backend, integer);
        EXPECT_EQ(descriptor.capabilities.required_cpu_features, features);
        EXPECT_EQ(descriptor.operations_and_types, kRegisterFusionCapabilities);
        EXPECT_EQ(descriptor.capabilities.min_bit_width, 1U);
        EXPECT_EQ(descriptor.capabilities.max_bit_width, 32U);
        EXPECT_EQ(descriptor.capabilities.block_size_mask, kSupportedBlockSizeMask);
        EXPECT_EQ(descriptor.capabilities.numerical_contract, NumericalContract::CanonicalModern);
        const bool has_all_kernels = descriptor.compress_f32 != nullptr && descriptor.compress_f64 != nullptr &&
                                     descriptor.decompress_f32 != nullptr && descriptor.decompress_f64 != nullptr;
        EXPECT_EQ(descriptor.capabilities.compiled, has_all_kernels);
        EXPECT_TRUE(descriptor.capabilities.thread_safe);
        EXPECT_TRUE(descriptor.capabilities.batch);
    }
}

}  // namespace
