#include <pernix/pernix.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;

constexpr std::array<int, 4> kRoundingModes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};

struct RoundingModeGuard {
    int original = std::fegetround();
    ~RoundingModeGuard() {
        if (original != -1) static_cast<void>(std::fesetround(original));
    }
};

template <unsigned Bits, typename FloatT>
void verify_quantize_rounding() {
    std::vector<FloatT> input_storage(34);
    const std::span<FloatT> input(input_storage.data() + 1, 31);
    const std::int64_t minimum = Bits == 1 ? 0 : -(std::int64_t{1} << (Bits - 1U));
    const std::int64_t maximum = Bits == 1 ? 1 : (std::int64_t{1} << (Bits - 1U)) - 1;
    const std::array<FloatT, 16> pattern{
        static_cast<FloatT>(minimum) - FloatT{2}, static_cast<FloatT>(minimum) - FloatT{0.5},
        static_cast<FloatT>(minimum), static_cast<FloatT>(minimum) + FloatT{0.5}, FloatT{-1.5}, FloatT{-0.5},
        FloatT{-0.0}, FloatT{0.5}, FloatT{1.5}, static_cast<FloatT>(maximum) - FloatT{0.5},
        static_cast<FloatT>(maximum), static_cast<FloatT>(maximum) + FloatT{1},
        std::numeric_limits<FloatT>::infinity(), -std::numeric_limits<FloatT>::infinity(),
        std::numeric_limits<FloatT>::quiet_NaN(), std::numeric_limits<FloatT>::max()};
    for (std::size_t index = 0; index < input.size(); ++index) input[index] = pattern[index % pattern.size()];

    std::vector<SignedQuantizedValue> scalar_storage(34, 0x5a5a5a5a);
    std::vector<SignedQuantizedValue> avx2_storage(34, 0x5a5a5a5a);
    const std::span<SignedQuantizedValue> scalar_output(scalar_storage.data() + 1, input.size());
    const std::span<SignedQuantizedValue> avx2_output(avx2_storage.data() + 1, input.size());
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>::quantize(input, FloatT{1}, scalar_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, Bits, FloatT>::quantize(input, FloatT{1}, avx2_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx2_output.begin()))
            << "Bits=" << Bits << " mode=" << mode << " FloatT=" << typeid(FloatT).name();
        EXPECT_EQ(scalar_storage.front(), 0x5a5a5a5a);
        EXPECT_EQ(scalar_storage.back(), 0x5a5a5a5a);
        EXPECT_EQ(avx2_storage.front(), 0x5a5a5a5a);
        EXPECT_EQ(avx2_storage.back(), 0x5a5a5a5a);
    }
}

template <typename FloatT, typename IntegerT>
void verify_dequantize_rounding() {
    constexpr std::array<std::uint32_t, 16> raw_values{
        0U, 1U, 2U, 65535U, 65536U, 0x7ffffffeU, 0x7fffffffU, 0x80000000U,
        0x80000001U, 0xffff0000U, 0xfffffffeU, 0xffffffffU, 16777217U, 16777219U, 0x01000001U, 0x00ffffffU};
    std::vector<IntegerT> input_storage(34);
    const std::span<IntegerT> input(input_storage.data() + 1, 31);
    for (std::size_t index = 0; index < input.size(); ++index) {
        const auto raw = raw_values[index % raw_values.size()];
        if constexpr (std::is_same_v<IntegerT, SignedQuantizedValue>) {
            input[index] = std::bit_cast<SignedQuantizedValue>(raw);
        } else {
            input[index] = raw;
        }
    }
    std::vector<FloatT> scalar_storage(34, FloatT{-7});
    std::vector<FloatT> avx2_storage(34, FloatT{-7});
    const std::span<FloatT> scalar_output(scalar_storage.data() + 1, input.size());
    const std::span<FloatT> avx2_output(avx2_storage.data() + 1, input.size());
    const FloatT scale = static_cast<FloatT>(0.123456789012345);
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, FloatT>::template dequantize<IntegerT>(input, scale,
                                                                                                                scalar_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 32, FloatT>::template dequantize<IntegerT>(input, scale,
                                                                                                              avx2_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx2_output.begin()))
            << "mode=" << mode << " FloatT=" << typeid(FloatT).name();
        EXPECT_EQ(scalar_storage.front(), FloatT{-7});
        EXPECT_EQ(scalar_storage.back(), FloatT{-7});
        EXPECT_EQ(avx2_storage.front(), FloatT{-7});
        EXPECT_EQ(avx2_storage.back(), FloatT{-7});
    }
}

template <typename FloatT>
void verify_mixed_pipelines() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    using Layout = pernix::detail::BlockLayout<bits, block_bytes>;
    std::array<FloatT, Layout::values> input{};
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<FloatT>(static_cast<int>(index % 127U) - 63) / FloatT{19};

    using ScalarCompressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::Scalar,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    using Avx2ScalarCompressor = pernix::StagedCompressor<pernix::backend::AVX2, pernix::backend::Scalar,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    using Avx2Bmi2Compressor = pernix::StagedCompressor<pernix::backend::AVX2, pernix::backend::BMI2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    std::array<u8, block_bytes> reference{}, avx2_scalar{}, avx2_bmi2{};
    ASSERT_EQ(ScalarCompressor::compress(input, FloatT{23}, reference), PERNIX_STATUS_OK);
    ASSERT_EQ(Avx2ScalarCompressor::compress(input, FloatT{23}, avx2_scalar), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_scalar, reference);
    const bool bmi2_available = pernix::detail::backend_available<pernix::backend::BMI2>();
    if (bmi2_available) {
        ASSERT_EQ(Avx2Bmi2Compressor::compress(input, FloatT{23}, avx2_bmi2), PERNIX_STATUS_OK);
        EXPECT_EQ(avx2_bmi2, reference);
    }

    using ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    using ScalarAvx2Decompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    using Bmi2Avx2Decompressor = pernix::StagedDecompressor<pernix::backend::BMI2, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    std::array<FloatT, Layout::values> scalar_decoded{}, avx2_scalar_decoded{}, bmi2_avx2_decoded{};
    ASSERT_EQ(ScalarDecompressor::decompress(reference, FloatT{1} / FloatT{23}, scalar_decoded, true), PERNIX_STATUS_OK);
    ASSERT_EQ(ScalarAvx2Decompressor::decompress(reference, FloatT{1} / FloatT{23}, avx2_scalar_decoded, true), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_scalar_decoded, scalar_decoded);
    if (bmi2_available) {
        ASSERT_EQ(Bmi2Avx2Decompressor::decompress(reference, FloatT{1} / FloatT{23}, bmi2_avx2_decoded, true),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(bmi2_avx2_decoded, scalar_decoded);
    }
}

template <typename FloatT, std::size_t... Indices>
void verify_quantize_matrix(std::index_sequence<Indices...>, FloatT) {
    (verify_quantize_rounding<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}
}  // namespace

TEST(Avx2StageTest, RegistryRequiresAvx2AndAdvertisesTypedOperations) {
    using namespace pernix::internal::dispatch_registry;
    const auto* descriptor = find_stage_backend(StageBackend::X86Avx2);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->required_cpu_features, CpuAvx2);
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    EXPECT_TRUE(descriptor->compiled);
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageQuantization, 32, 64, StageFloat32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageDequantization, 1, 1024, StageRawU32, true, true));
    EXPECT_FALSE(supports_stage_operation(*descriptor, StagePacking, 12, 64, StageRawU32));
    pernix::internal::CpuFeatures avx2_only{};
    avx2_only.avx2 = true;
    EXPECT_TRUE(stage_runtime_supported(*descriptor, avx2_only));
    avx2_only.avx2 = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, avx2_only));
#else
    EXPECT_FALSE(descriptor->compiled);
#endif
}

TEST(Avx2StageTest, UncompiledStageReturnsUnsupportedImplementation) {
#if !defined(PERNIX_BUILD_X86_AVX2_STAGES)
    EXPECT_FALSE(pernix::detail::backend_available<pernix::backend::AVX2>());
    std::array<float, 8> values{};
    std::array<i32, 8> quantized{};
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX2, 8, float>::quantize(values, 1.0F, quantized)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
#endif
}

TEST(Avx2StageTest, QuantizationMatchesScalarForEveryWidthAndRoundingMode) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>()) GTEST_SKIP() << "AVX2 stage unavailable";
    const RoundingModeGuard rounding_guard{};
    verify_quantize_matrix(std::make_index_sequence<32>{}, float{});
    verify_quantize_matrix(std::make_index_sequence<32>{}, double{});
}

TEST(Avx2StageTest, FullRangeSignedAndUnsignedDequantizationMatchesScalar) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>()) GTEST_SKIP() << "AVX2 stage unavailable";
    verify_dequantize_rounding<float, SignedQuantizedValue>();
    verify_dequantize_rounding<float, RawPackedValue>();
    verify_dequantize_rounding<double, SignedQuantizedValue>();
    verify_dequantize_rounding<double, RawPackedValue>();
}

TEST(Avx2StageTest, Avx2StagesComposeWithScalarAndBmi2PackingStages) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>()) GTEST_SKIP() << "AVX2 stage unavailable";
    verify_mixed_pipelines<float>();
    verify_mixed_pipelines<double>();
}

TEST(Avx2StageTest, OpenMpStagesMatchScalarUnderEveryRoundingMode) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>()) GTEST_SKIP() << "AVX2 stage unavailable";
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP unavailable";
    constexpr std::size_t count = 8195;
    std::vector<float> float_input(count);
    std::vector<i32> scalar_quantized(count), avx2_quantized(count);
    std::vector<u32> integer_input(count);
    std::vector<float> scalar_float(count), avx2_float(count);
    for (std::size_t index = 0; index < count; ++index) {
        float_input[index] = static_cast<float>(static_cast<int>(index % 4001U) - 2000) * 0.125F;
        integer_input[index] = static_cast<u32>(index * 0x9e3779b9U);
    }
    const pernix::execution::OpenMP policy{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        pernix::execution::Report scalar_report{}, avx2_report{};
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, float>::quantize(float_input, 1.25F, scalar_quantized,
                                                                                    policy, &scalar_report)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, float>::quantize(float_input, 1.25F, avx2_quantized,
                                                                                  policy, &avx2_report)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_quantized, avx2_quantized);
        EXPECT_EQ(avx2_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_GT(avx2_report.actual_threads, 1U);

        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, float>::dequantize<RawPackedValue>(
                      integer_input, 0.125F, scalar_float, policy)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 32, float>::dequantize<RawPackedValue>(
                      integer_input, 0.125F, avx2_float, policy)), PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_float, avx2_float);
    }
}

TEST(Avx2StageTest, PolicyCallsRejectUnavailableBackendBeforeTouchingOutput) {
#if !defined(PERNIX_BUILD_X86_AVX2_STAGES)
    std::array<float, 8> float_input{};
    std::array<i32, 8> quantized{};
    quantized.fill(0x12345678);
    const pernix::execution::OpenMP policy{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX2, 8, float>::quantize(
                  float_input, 1.0F, quantized, policy)), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_EQ(quantized, (std::array<i32, 8>{0x12345678, 0x12345678, 0x12345678, 0x12345678,
                                              0x12345678, 0x12345678, 0x12345678, 0x12345678}));
#endif
}
