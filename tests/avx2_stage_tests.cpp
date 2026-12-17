#include <pernix/detail/cpu_features.hpp>
#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;

constexpr std::array<int, 4> kRoundingModes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};

struct RoundingModeGuard {
    int original = std::fegetround();

    ~RoundingModeGuard() {
        if (original != -1)
            static_cast<void>(std::fesetround(original));
    }
};

template <unsigned Bits, typename FloatT>
void verify_quantize_rounding() {
    const std::int64_t minimum = Bits == 1 ? 0 : -(std::int64_t{1} << (Bits - 1U));
    const std::int64_t maximum = Bits == 1 ? 1 : (std::int64_t{1} << (Bits - 1U)) - 1;
    std::vector<FloatT> pattern{FloatT{0},
                                FloatT{0},
                                -FloatT{0},
                                FloatT{1},
                                FloatT{-1},
                                FloatT{2},
                                FloatT{-2},
                                FloatT{0.5},
                                FloatT{-0.5},
                                FloatT{1.5},
                                FloatT{-1.5},
                                std::nextafter(FloatT{0.5}, FloatT{0}),
                                std::nextafter(FloatT{0.5}, FloatT{1}),
                                std::nextafter(FloatT{-0.5}, FloatT{-1}),
                                std::nextafter(FloatT{-0.5}, FloatT{0}),
                                static_cast<FloatT>(minimum) - FloatT{1},
                                static_cast<FloatT>(minimum),
                                std::nextafter(static_cast<FloatT>(minimum), -std::numeric_limits<FloatT>::infinity()),
                                std::nextafter(static_cast<FloatT>(minimum), std::numeric_limits<FloatT>::infinity()),
                                std::nextafter(static_cast<FloatT>(maximum), -std::numeric_limits<FloatT>::infinity()),
                                static_cast<FloatT>(maximum),
                                std::nextafter(static_cast<FloatT>(maximum), std::numeric_limits<FloatT>::infinity()),
                                std::numeric_limits<FloatT>::infinity(),
                                -std::numeric_limits<FloatT>::infinity(),
                                std::numeric_limits<FloatT>::quiet_NaN(),
                                std::numeric_limits<FloatT>::denorm_min(),
                                -std::numeric_limits<FloatT>::denorm_min(),
                                std::numeric_limits<FloatT>::max()};
    if constexpr (Bits >= 25U) {
        for (int exponent = 24; exponent <= 31; ++exponent) {
            const FloatT power = std::ldexp(FloatT{1}, exponent);
            pattern.push_back(std::nextafter(power, FloatT{0}));
            pattern.push_back(power);
            pattern.push_back(std::nextafter(power, std::numeric_limits<FloatT>::infinity()));
            pattern.push_back(-std::nextafter(power, FloatT{0}));
            pattern.push_back(-power);
            pattern.push_back(-std::nextafter(power, std::numeric_limits<FloatT>::infinity()));
        }
    }
    std::vector<FloatT> input_storage(pattern.size() + 2U, FloatT{91});
    const std::span<FloatT> input(input_storage.data() + 1U, pattern.size());
    std::copy(pattern.begin(), pattern.end(), input.begin());

    std::vector<SignedQuantizedValue> scalar_storage(input.size() + 2U, 0x5a5a5a5a);
    std::vector<SignedQuantizedValue> avx2_storage(input.size() + 2U, 0x5a5a5a5a);
    const std::span<SignedQuantizedValue> scalar_output(scalar_storage.data() + 1U, input.size());
    const std::span<SignedQuantizedValue> avx2_output(avx2_storage.data() + 1U, input.size());
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>::quantize(input, FloatT{1}, scalar_output)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, Bits, FloatT>::quantize(input, FloatT{1}, avx2_output)), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx2_output.begin()))
            << "Bits=" << Bits << " mode=" << mode << " FloatT=" << typeid(FloatT).name();
        EXPECT_EQ(scalar_storage.front(), 0x5a5a5a5a);
        EXPECT_EQ(scalar_storage.back(), 0x5a5a5a5a);
        EXPECT_EQ(avx2_storage.front(), 0x5a5a5a5a);
        EXPECT_EQ(avx2_storage.back(), 0x5a5a5a5a);
    }

    const std::array<FloatT, 16> overflow_pattern{FloatT{0},
                                                  -FloatT{0},
                                                  FloatT{1},
                                                  FloatT{-1},
                                                  FloatT{2},
                                                  FloatT{-2},
                                                  std::numeric_limits<FloatT>::denorm_min(),
                                                  -std::numeric_limits<FloatT>::denorm_min(),
                                                  std::numeric_limits<FloatT>::max(),
                                                  -std::numeric_limits<FloatT>::max(),
                                                  std::numeric_limits<FloatT>::infinity(),
                                                  -std::numeric_limits<FloatT>::infinity(),
                                                  std::numeric_limits<FloatT>::quiet_NaN(),
                                                  FloatT{0.5},
                                                  FloatT{-0.5},
                                                  FloatT{3}};
    std::vector<SignedQuantizedValue> overflow_scalar(overflow_pattern.size() + 2U, 0x5a5a5a5a);
    std::vector<SignedQuantizedValue> overflow_avx2(overflow_pattern.size() + 2U, 0x5a5a5a5a);
    const std::span<SignedQuantizedValue> overflow_scalar_output(overflow_scalar.data() + 1U, overflow_pattern.size());
    const std::span<SignedQuantizedValue> overflow_avx2_output(overflow_avx2.data() + 1U, overflow_pattern.size());
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>::quantize(overflow_pattern, std::numeric_limits<FloatT>::max(),
                                                                                      overflow_scalar_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, Bits, FloatT>::quantize(overflow_pattern, std::numeric_limits<FloatT>::max(),
                                                                                    overflow_avx2_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(overflow_avx2_output.begin(), overflow_avx2_output.end(), overflow_scalar_output.begin()))
            << "multiplication overflow, Bits=" << Bits << " mode=" << mode;
        EXPECT_EQ(overflow_scalar.front(), 0x5a5a5a5a);
        EXPECT_EQ(overflow_scalar.back(), 0x5a5a5a5a);
        EXPECT_EQ(overflow_avx2.front(), 0x5a5a5a5a);
        EXPECT_EQ(overflow_avx2.back(), 0x5a5a5a5a);
    }
}

template <unsigned Bits, typename FloatT, typename IntegerT>
void verify_dequantize_rounding() {
    std::vector<std::uint32_t> raw_values{0U,          1U,          2U,        0x7fffffffU, 0x80000000U, 0x80000001U, 0xffffff00U,
                                          0xfffffffeU, 0xffffffffU, 16777217U, 16777219U,   0x01000001U, 0x00ffffffU};
    for (unsigned exponent = 22U; exponent <= 31U; ++exponent) {
        const auto boundary = std::uint32_t{1} << exponent;
        raw_values.push_back(boundary - 1U);
        raw_values.push_back(boundary);
        if (boundary != 0x80000000U)
            raw_values.push_back(boundary + 1U);
    }
    std::vector<IntegerT> input_storage(raw_values.size() + 2U);
    const std::span<IntegerT> input(input_storage.data() + 1U, raw_values.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        const auto raw = raw_values[index];
        if constexpr (std::is_same_v<IntegerT, SignedQuantizedValue>) {
            input[index] = std::bit_cast<SignedQuantizedValue>(raw);
        } else {
            input[index] = raw;
        }
    }
    std::vector<FloatT> scalar_storage(input.size() + 2U, FloatT{-7});
    std::vector<FloatT> avx2_storage(input.size() + 2U, FloatT{-7});
    const std::span<FloatT> scalar_output(scalar_storage.data() + 1U, input.size());
    const std::span<FloatT> avx2_output(avx2_storage.data() + 1U, input.size());
    const FloatT scale = static_cast<FloatT>(0.123456789012345);
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, Bits, FloatT>::template dequantize<IntegerT>(input, scale, scalar_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, Bits, FloatT>::template dequantize<IntegerT>(input, scale, avx2_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx2_output.begin()))
            << "mode=" << mode << " FloatT=" << typeid(FloatT).name();
        EXPECT_EQ(scalar_storage.front(), FloatT{-7});
        EXPECT_EQ(scalar_storage.back(), FloatT{-7});
        EXPECT_EQ(avx2_storage.front(), FloatT{-7});
        EXPECT_EQ(avx2_storage.back(), FloatT{-7});
    }

    const FloatT overflow_scale = std::numeric_limits<FloatT>::max();
    ASSERT_EQ(
        (pernix::Dequantizer<pernix::backend::Scalar, Bits, FloatT>::template dequantize<IntegerT>(input, overflow_scale, scalar_output)),
        PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, Bits, FloatT>::template dequantize<IntegerT>(input, overflow_scale, avx2_output)),
              PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(avx2_output.begin(), avx2_output.end(), scalar_output.begin())) << "multiplication overflow, Bits=" << Bits;
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
void verify_mixed_pipeline_configuration() {
    constexpr unsigned bits           = Bits;
    constexpr std::size_t block_bytes = BlockBytes;
    constexpr std::size_t blocks      = 3;
    using Layout                      = pernix::detail::BlockLayout<bits, block_bytes>;
    std::vector<FloatT> input(Layout::values * blocks);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<FloatT>(static_cast<int>((index * 37U + bits * 11U) % 2049U) - 1024) / FloatT{32};

    SCOPED_TRACE(::testing::Message() << "Bits=" << bits << " BlockBytes=" << block_bytes << " FloatT=" << typeid(FloatT).name());

    using ScalarCompressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::Scalar, pernix::ScalarQuantizationPolicy,
                                                      pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    using Avx2ScalarCompressor = pernix::StagedCompressor<pernix::backend::AVX2, pernix::backend::Scalar, pernix::ScalarQuantizationPolicy,
                                                          pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    using Avx2Bmi2Compressor   = pernix::StagedCompressor<pernix::backend::AVX2, pernix::backend::BMI2, pernix::ScalarQuantizationPolicy,
                                                          pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    using ScalarBmi2Compressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::BMI2, pernix::ScalarQuantizationPolicy,
                                                          pernix::ScalarPackingPolicy, bits, block_bytes, FloatT>;
    std::vector<u8> reference(block_bytes * blocks), avx2_scalar(block_bytes * blocks), scalar_bmi2(block_bytes * blocks),
        avx2_bmi2(block_bytes * blocks);
    ASSERT_EQ(ScalarCompressor::compress_blocks(input, FloatT{4}, reference, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(Avx2ScalarCompressor::compress_blocks(input, FloatT{4}, avx2_scalar, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_scalar, reference);

    std::vector<u8> scalar_single(block_bytes), avx2_single(block_bytes);
    const std::span<const FloatT> first_block(input.data(), Layout::values);
    ASSERT_EQ(ScalarCompressor::compress(first_block, FloatT{4}, scalar_single), PERNIX_STATUS_OK);
    ASSERT_EQ(Avx2ScalarCompressor::compress(first_block, FloatT{4}, avx2_single), PERNIX_STATUS_OK);
    EXPECT_EQ(avx2_single, scalar_single);
    EXPECT_TRUE(std::equal(scalar_single.begin(), scalar_single.end(), reference.begin()));

    const bool bmi2_available = pernix::detail::backend_available<pernix::backend::BMI2>();
    if (bmi2_available) {
        ASSERT_EQ(ScalarBmi2Compressor::compress_blocks(input, FloatT{4}, scalar_bmi2, blocks), PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_bmi2, reference);
        ASSERT_EQ(Avx2Bmi2Compressor::compress_blocks(input, FloatT{4}, avx2_bmi2, blocks), PERNIX_STATUS_OK);
        EXPECT_EQ(avx2_bmi2, reference);
    }

    using ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::Scalar, pernix::ScalarUnpackingPolicy,
                                                          pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    using ScalarAvx2Decompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::AVX2, pernix::ScalarUnpackingPolicy,
                                                              pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    using Bmi2Avx2Decompressor   = pernix::StagedDecompressor<pernix::backend::BMI2, pernix::backend::AVX2, pernix::ScalarUnpackingPolicy,
                                                              pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    using Bmi2ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::BMI2, pernix::backend::Scalar, pernix::ScalarUnpackingPolicy,
                                                              pernix::ScalarDequantizationPolicy, bits, block_bytes, FloatT>;
    std::vector<FloatT> scalar_decoded(Layout::values * blocks), avx2_scalar_decoded(Layout::values * blocks),
        bmi2_scalar_decoded(Layout::values * blocks), bmi2_avx2_decoded(Layout::values * blocks);
    for (const bool sign_values : {true, false}) {
        ASSERT_EQ(ScalarDecompressor::decompress_blocks(reference, FloatT{0.25}, scalar_decoded, blocks, sign_values), PERNIX_STATUS_OK);
        ASSERT_EQ(ScalarAvx2Decompressor::decompress_blocks(reference, FloatT{0.25}, avx2_scalar_decoded, blocks, sign_values),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(avx2_scalar_decoded, scalar_decoded);
        if (bmi2_available) {
            ASSERT_EQ(Bmi2ScalarDecompressor::decompress_blocks(reference, FloatT{0.25}, bmi2_scalar_decoded, blocks, sign_values),
                      PERNIX_STATUS_OK);
            EXPECT_EQ(bmi2_scalar_decoded, scalar_decoded);
            ASSERT_EQ(Bmi2Avx2Decompressor::decompress_blocks(reference, FloatT{0.25}, bmi2_avx2_decoded, blocks, sign_values),
                      PERNIX_STATUS_OK);
            EXPECT_EQ(bmi2_avx2_decoded, scalar_decoded);
        }
    }
}

template <typename FloatT, std::size_t... Indices>
void verify_quantize_matrix(std::index_sequence<Indices...>, FloatT) {
    (verify_quantize_rounding<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}

template <unsigned Bits, typename FloatT, typename IntegerT>
void verify_dequantize_width() {
    verify_dequantize_rounding<Bits, FloatT, IntegerT>();
}

template <typename FloatT, typename IntegerT, std::size_t... Indices>
void verify_dequantize_matrix(std::index_sequence<Indices...>, FloatT, IntegerT*) {
    (verify_dequantize_width<static_cast<unsigned>(Indices + 1U), FloatT, IntegerT>(), ...);
}

template <std::size_t BlockBytes, typename FloatT, std::size_t... Indices>
void verify_mixed_pipeline_widths(std::index_sequence<Indices...>, FloatT) {
    (verify_mixed_pipeline_configuration<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>(), ...);
}

template <typename FloatT>
void verify_mixed_pipeline_matrix() {
    verify_mixed_pipeline_widths<64>(std::make_index_sequence<32>{}, FloatT{});
    verify_mixed_pipeline_widths<128>(std::make_index_sequence<32>{}, FloatT{});
    verify_mixed_pipeline_widths<256>(std::make_index_sequence<32>{}, FloatT{});
    verify_mixed_pipeline_widths<512>(std::make_index_sequence<32>{}, FloatT{});
    verify_mixed_pipeline_widths<1024>(std::make_index_sequence<32>{}, FloatT{});
}

template <typename FloatT>
void verify_tail_lengths() {
    constexpr std::array<std::size_t, 18> lengths{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    constexpr std::size_t maximum_length            = 65;
    constexpr SignedQuantizedValue quantized_canary = 0x5a5a5a5a;
    constexpr FloatT float_canary                   = FloatT{-71};
    for (const auto length : lengths) {
        std::vector<FloatT> input_storage(maximum_length + 2U, FloatT{91});
        std::vector<SignedQuantizedValue> scalar_storage(length + 2U, quantized_canary);
        std::vector<SignedQuantizedValue> avx2_storage(length + 2U, quantized_canary);
        for (std::size_t index = 0; index < length; ++index)
            input_storage[index + 1U] = static_cast<FloatT>(static_cast<int>(index % 17U) - 8) / FloatT{3};
        const std::span<const FloatT> input(input_storage.data() + 1U, length);
        const std::span<SignedQuantizedValue> scalar_output(scalar_storage.data() + 1U, length);
        const std::span<SignedQuantizedValue> avx2_output(avx2_storage.data() + 1U, length);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 12, FloatT>::quantize(input, FloatT{4}, scalar_output)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 12, FloatT>::quantize(input, FloatT{4}, avx2_output)), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx2_output.begin())) << "length=" << length;
        EXPECT_EQ(scalar_storage.front(), quantized_canary);
        EXPECT_EQ(scalar_storage.back(), quantized_canary);
        EXPECT_EQ(avx2_storage.front(), quantized_canary);
        EXPECT_EQ(avx2_storage.back(), quantized_canary);

        std::vector<RawPackedValue> raw_storage(maximum_length + 2U, 0xabcdefabU);
        std::vector<FloatT> scalar_float_storage(length + 2U, float_canary);
        std::vector<FloatT> avx2_float_storage(length + 2U, float_canary);
        for (std::size_t index = 0; index < length; ++index)
            raw_storage[index + 1U] = static_cast<RawPackedValue>(index * 0x9e3779b9U);
        const std::span<const RawPackedValue> raw_input(raw_storage.data() + 1U, length);
        const std::span<FloatT> scalar_float_output(scalar_float_storage.data() + 1U, length);
        const std::span<FloatT> avx2_float_output(avx2_float_storage.data() + 1U, length);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 12, FloatT>::template dequantize<RawPackedValue>(raw_input, FloatT{0.125},
                                                                                                                 scalar_float_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 12, FloatT>::template dequantize<RawPackedValue>(raw_input, FloatT{0.125},
                                                                                                               avx2_float_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_float_output.begin(), scalar_float_output.end(), avx2_float_output.begin()))
            << "dequantize length=" << length;
        EXPECT_EQ(scalar_float_storage.front(), float_canary);
        EXPECT_EQ(scalar_float_storage.back(), float_canary);
        EXPECT_EQ(avx2_float_storage.front(), float_canary);
        EXPECT_EQ(avx2_float_storage.back(), float_canary);
        EXPECT_EQ(raw_storage.front(), 0xabcdefabU);
        EXPECT_EQ(raw_storage.back(), 0xabcdefabU);
    }

    const std::array<FloatT, 3> invalid_quant_input{FloatT{1}, FloatT{2}, FloatT{3}};
    std::array<SignedQuantizedValue, 2> invalid_quant_output{0x12345678, 0x12345678};
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX2, 12, FloatT>::quantize(invalid_quant_input, FloatT{1}, invalid_quant_output)),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(invalid_quant_output, (std::array<SignedQuantizedValue, 2>{0x12345678, 0x12345678}));

    const std::array<RawPackedValue, 3> invalid_dequant_input{1U, 2U, 3U};
    std::array<FloatT, 2> invalid_dequant_output{float_canary, float_canary};
    EXPECT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 12, FloatT>::template dequantize<RawPackedValue>(invalid_dequant_input, FloatT{1},
                                                                                                           invalid_dequant_output)),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(invalid_dequant_output, (std::array<FloatT, 2>{float_canary, float_canary}));
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
struct MxcsrGuard {
    unsigned int original = _mm_getcsr();

    ~MxcsrGuard() { _mm_setcsr(original); }
};

template <typename FloatT, typename IntegerT>
void verify_ftz_daz_subnormal_behavior() {
    std::array<FloatT, 16> input{};
    for (std::size_t index = 0; index < input.size(); ++index) {
        switch (index % 8U) {
            case 0:
                input[index] = FloatT{0};
                break;
            case 1:
                input[index] = -FloatT{0};
                break;
            case 2:
                input[index] = std::numeric_limits<FloatT>::denorm_min();
                break;
            case 3:
                input[index] = -std::numeric_limits<FloatT>::denorm_min();
                break;
            case 4:
                input[index] = std::numeric_limits<FloatT>::min();
                break;
            case 5:
                input[index] = -std::numeric_limits<FloatT>::min();
                break;
            case 6:
                input[index] = std::nextafter(FloatT{0}, FloatT{1});
                break;
            default:
                input[index] = std::nextafter(FloatT{0}, FloatT{-1});
                break;
        }
    }
    std::array<SignedQuantizedValue, 16> scalar_quantized{}, avx2_quantized{};
    std::array<IntegerT, 16> integers{};
    std::array<FloatT, 16> scalar_values{}, avx2_values{};
    for (std::size_t index = 0; index < integers.size(); ++index) {
        if constexpr (std::is_same_v<IntegerT, SignedQuantizedValue>)
            integers[index] = static_cast<IntegerT>(static_cast<int>(index) - 8);
        else
            integers[index] = static_cast<IntegerT>(index * 0x11111111U);
    }

    MxcsrGuard guard;
    constexpr unsigned int kDaz         = 1U << 6U;
    constexpr unsigned int kFtz         = 1U << 15U;
    constexpr unsigned int kControlMask = kDaz | kFtz;
    for (const unsigned int flags : {0U, kDaz, kFtz, kDaz | kFtz}) {
        const unsigned int configured = (guard.original & ~kControlMask) | flags;
        _mm_setcsr(configured);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, FloatT>::quantize(input, FloatT{1}, scalar_quantized)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, FloatT>::quantize(input, FloatT{1}, avx2_quantized)), PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_quantized, avx2_quantized) << "FTZ/DAZ bits=" << flags;
        EXPECT_EQ(_mm_getcsr() & kControlMask, configured & kControlMask);

        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, FloatT>::template dequantize<IntegerT>(
                      integers, std::numeric_limits<FloatT>::min(), scalar_values)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 32, FloatT>::template dequantize<IntegerT>(
                      integers, std::numeric_limits<FloatT>::min(), avx2_values)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_values, avx2_values) << "dequantize FTZ/DAZ bits=" << flags;
        EXPECT_EQ(_mm_getcsr() & kControlMask, configured & kControlMask);
    }
}
#endif
}  // namespace

TEST(Avx2StageTest, RegistryRequiresAvx2AndAdvertisesTypedOperations) {
    using namespace pernix::internal::dispatch_registry;
    const auto* descriptor = find_stage_backend(StageBackend::X86Avx2);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->capabilities.common.required_cpu_features, CpuAvx2);
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    EXPECT_TRUE(descriptor->capabilities.common.compiled);
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageQuantization, 32, 64, StageFloat32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageDequantization, 1, 1024, StageRawU32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 12, 64, StageRawU32));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 32, 1024, StageSignedI32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageUnpacking, 1, 64, StagePackedBytes));
    pernix::internal::CpuFeatures avx2_only{};
    avx2_only.avx2 = true;
    EXPECT_TRUE(stage_runtime_supported(*descriptor, avx2_only));
    avx2_only.avx2 = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, avx2_only));
#else
    EXPECT_FALSE(descriptor->capabilities.common.compiled);
#endif
}

TEST(Avx2StageTest, CpuDetectionRequiresAvx2AndOsExtendedState) {
    using pernix::internal::avx2_usable;
    using pernix::internal::avx_state_enabled;
    EXPECT_TRUE(avx_state_enabled(true, true, 0x6U));
    EXPECT_FALSE(avx_state_enabled(false, true, 0x6U));
    EXPECT_FALSE(avx_state_enabled(true, false, 0x6U));
    EXPECT_FALSE(avx_state_enabled(true, true, 0x2U));
    EXPECT_FALSE(avx_state_enabled(true, true, 0x4U));
    EXPECT_TRUE(avx2_usable(true, true, true, 0x6U));
    EXPECT_FALSE(avx2_usable(false, true, true, 0x6U));
    EXPECT_FALSE(avx2_usable(true, false, true, 0x6U));
    EXPECT_FALSE(avx2_usable(true, true, false, 0x6U));
    EXPECT_FALSE(avx2_usable(true, true, true, 0x2U));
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
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    const RoundingModeGuard rounding_guard{};
    verify_quantize_matrix(std::make_index_sequence<32>{}, float{});
    verify_quantize_matrix(std::make_index_sequence<32>{}, double{});
}

TEST(Avx2StageTest, QuantizationMatchesIndependentBoundaryExpectations) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    constexpr std::array<float, 16> input{0.0F,
                                          -0.0F,
                                          0.5F,
                                          1.5F,
                                          -0.5F,
                                          -1.5F,
                                          std::numeric_limits<float>::quiet_NaN(),
                                          std::numeric_limits<float>::infinity(),
                                          -std::numeric_limits<float>::infinity(),
                                          3000.0F,
                                          -3000.0F,
                                          1.0F,
                                          -1.0F,
                                          std::numeric_limits<float>::denorm_min(),
                                          2.0F,
                                          -2.0F};
    std::array<i32, 16> output{};
    const RoundingModeGuard rounding_guard{};
    constexpr std::array<std::array<i32, 16>, 4> expected{
        {
         {{0, 0, 0, 2, 0, -2, 0, 2047, -2048, 2047, -2048, 1, -1, 0, 2, -2}},
         {{0, 0, 0, 1, -1, -2, 0, 2047, -2048, 2047, -2048, 1, -1, 0, 2, -2}},
         {{0, 0, 1, 2, 0, -1, 0, 2047, -2048, 2047, -2048, 1, -1, 1, 2, -2}},
         {{0, 0, 0, 1, 0, -1, 0, 2047, -2048, 2047, -2048, 1, -1, 0, 2, -2}},
         }
    };
    for (std::size_t index = 0; index < kRoundingModes.size(); ++index) {
        ASSERT_EQ(std::fesetround(kRoundingModes[index]), 0);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 12, float>::quantize(input, 1.0F, output)), PERNIX_STATUS_OK);
        EXPECT_EQ(output, expected[index]) << "mode=" << kRoundingModes[index];
    }

    constexpr std::array<float, 7> width32_input{2147483520.0F,
                                                 2147483648.0F,
                                                 -2147483648.0F,
                                                 -2147483904.0F,
                                                 std::numeric_limits<float>::quiet_NaN(),
                                                 std::numeric_limits<float>::infinity(),
                                                 -std::numeric_limits<float>::infinity()};
    std::array<i32, 7> width32_output{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, float>::quantize(width32_input, 1.0F, width32_output)), PERNIX_STATUS_OK);
    EXPECT_EQ(width32_output,
              (std::array<i32, 7>{2147483520, std::numeric_limits<i32>::max(), std::numeric_limits<i32>::min(),
                                  std::numeric_limits<i32>::min(), 0, std::numeric_limits<i32>::max(), std::numeric_limits<i32>::min()}));

    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    const std::array<float, 10> width1_input{-1.0F,
                                             -0.0F,
                                             0.0F,
                                             0.49F,
                                             0.5F,
                                             0.51F,
                                             1.0F,
                                             1.5F,
                                             std::numeric_limits<float>::infinity(),
                                             std::numeric_limits<float>::quiet_NaN()};
    std::array<i32, 10> width1_output{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 1, float>::quantize(width1_input, 1.0F, width1_output)), PERNIX_STATUS_OK);
    EXPECT_EQ(width1_output, (std::array<i32, 10>{0, 0, 0, 0, 0, 1, 1, 1, 1, 0}));

    const std::array<double, 10> width1_double_input{
        -1.0, -0.0, 0.0, 0.49, 0.5, 0.51, 1.0, 1.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    std::array<i32, 10> width1_double_output{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 1, double>::quantize(width1_double_input, 1.0, width1_double_output)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(width1_double_output, (std::array<i32, 10>{0, 0, 0, 0, 0, 1, 1, 1, 1, 0}));
}

TEST(Avx2StageTest, FullRangeSignedAndUnsignedDequantizationMatchesScalar) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    verify_dequantize_matrix(std::make_index_sequence<32>{}, float{}, static_cast<SignedQuantizedValue*>(nullptr));
    verify_dequantize_matrix(std::make_index_sequence<32>{}, float{}, static_cast<RawPackedValue*>(nullptr));
    verify_dequantize_matrix(std::make_index_sequence<32>{}, double{}, static_cast<SignedQuantizedValue*>(nullptr));
    verify_dequantize_matrix(std::make_index_sequence<32>{}, double{}, static_cast<RawPackedValue*>(nullptr));
}

TEST(Avx2StageTest, ArbitraryTailLengthsUseExactSpanBounds) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    verify_tail_lengths<float>();
    verify_tail_lengths<double>();
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
TEST(Avx2StageTest, SubnormalBehaviorPreservesFtzAndDazSettings) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    verify_ftz_daz_subnormal_behavior<float, SignedQuantizedValue>();
    verify_ftz_daz_subnormal_behavior<float, RawPackedValue>();
    verify_ftz_daz_subnormal_behavior<double, SignedQuantizedValue>();
    verify_ftz_daz_subnormal_behavior<double, RawPackedValue>();
}
#endif

TEST(Avx2StageTest, Avx2StagesComposeWithScalarAndBmi2PackingStages) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    verify_mixed_pipeline_matrix<float>();
    verify_mixed_pipeline_matrix<double>();
}

TEST(Avx2StageTest, OpenMpStagesMatchScalarUnderEveryRoundingMode) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    if (!pernix::execution::openmp_available())
        GTEST_SKIP() << "OpenMP unavailable";
    constexpr std::size_t count = 8195;
    std::vector<float> float_input(count);
    std::vector<i32> scalar_quantized(count), avx2_quantized(count);
    std::vector<u32> integer_input(count);
    std::vector<float> scalar_float(count), avx2_float(count);
    std::vector<i32> signed_integer_input(count);
    std::vector<double> double_input(count);
    std::vector<i32> scalar_double_quantized(count), avx2_double_quantized(count);
    std::vector<double> scalar_double(count), avx2_double(count);
    for (std::size_t index = 0; index < count; ++index) {
        float_input[index]          = static_cast<float>(static_cast<int>(index % 4001U) - 2000) * 0.125F;
        integer_input[index]        = static_cast<u32>(index * 0x9e3779b9U);
        signed_integer_input[index] = static_cast<i32>(static_cast<int>(index % 4001U) - 2000);
        double_input[index]         = static_cast<double>(static_cast<int>(index % 4001U) - 2000) * 0.125;
    }
    const pernix::execution::OpenMP policy{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        pernix::execution::Report scalar_report{}, avx2_report{};
        ASSERT_EQ(
            (pernix::Quantizer<pernix::backend::Scalar, 32, float>::quantize(float_input, 1.25F, scalar_quantized, policy, &scalar_report)),
            PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, float>::quantize(float_input, 1.25F, avx2_quantized, policy, &avx2_report)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_quantized, avx2_quantized);
        EXPECT_EQ(avx2_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_GT(avx2_report.actual_threads, 1U);

        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, double>::quantize(double_input, 1.25, scalar_double_quantized, policy)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, double>::quantize(double_input, 1.25, avx2_double_quantized, policy)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_double_quantized, avx2_double_quantized);

        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, float>::dequantize<RawPackedValue>(integer_input, 0.125F, scalar_float,
                                                                                                       policy)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ(
            (pernix::Dequantizer<pernix::backend::AVX2, 32, float>::dequantize<RawPackedValue>(integer_input, 0.125F, avx2_float, policy)),
            PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_float, avx2_float);

        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, float>::dequantize<SignedQuantizedValue>(signed_integer_input, 0.125F,
                                                                                                             scalar_float, policy)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 32, float>::dequantize<SignedQuantizedValue>(signed_integer_input, 0.125F,
                                                                                                           avx2_float, policy)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_float, avx2_float);

        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, double>::dequantize<RawPackedValue>(integer_input, 0.125, scalar_double,
                                                                                                        policy)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ(
            (pernix::Dequantizer<pernix::backend::AVX2, 32, double>::dequantize<RawPackedValue>(integer_input, 0.125, avx2_double, policy)),
            PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_double, avx2_double);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, double>::dequantize<SignedQuantizedValue>(signed_integer_input, 0.125,
                                                                                                              scalar_double, policy)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX2, 32, double>::dequantize<SignedQuantizedValue>(signed_integer_input, 0.125,
                                                                                                            avx2_double, policy)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(scalar_double, avx2_double);
    }

    std::vector<i32> one_thread_avx2(count);
    pernix::execution::Report one_thread_report{};
    const pernix::execution::OpenMP single_thread{.threads = 1, .min_bytes_per_thread = 0, .force_parallel = true};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 32, float>::quantize(float_input, 1.25F, one_thread_avx2, single_thread,
                                                                             &one_thread_report)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(one_thread_avx2, scalar_quantized);
    EXPECT_EQ(one_thread_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
    EXPECT_EQ(one_thread_report.actual_threads, 1U);

    std::array<float, 3> small_input{0.5F, -1.5F, 2.5F};
    std::array<i32, 3> small_scalar{}, small_avx2{};
    pernix::execution::Report forced_report{}, automatic_report{};
    const pernix::execution::OpenMP small_forced{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    const pernix::execution::OpenMP automatic{.threads = 4, .min_bytes_per_thread = 65536, .force_parallel = false};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 12, float>::quantize(small_input, 1.0F, small_scalar, small_forced)),
              PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 12, float>::quantize(small_input, 1.0F, small_avx2, small_forced, &forced_report)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(small_avx2, small_scalar);
    EXPECT_EQ(forced_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
    EXPECT_LE(forced_report.actual_threads, small_input.size());
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX2, 12, float>::quantize(small_input, 1.0F, small_avx2, automatic, &automatic_report)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(small_avx2, small_scalar);
    EXPECT_EQ(automatic_report.effective, pernix::execution::EffectivePolicy::Sequential);
    EXPECT_EQ(automatic_report.fallback, pernix::execution::FallbackReason::Threshold);
}

TEST(Avx2StageTest, ConcurrentIndependentCallersKeepOutputsDisjoint) {
    if (!pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2 stage unavailable";
    constexpr std::size_t count   = 8195;
    constexpr std::size_t clients = 4;
    std::array<std::vector<float>, clients> inputs;
    std::array<std::vector<i32>, clients> scalar_outputs, avx2_outputs;
    std::array<pernix_status, clients> statuses{};
    for (std::size_t client = 0; client < clients; ++client) {
        inputs[client].resize(count);
        scalar_outputs[client].resize(count);
        avx2_outputs[client].resize(count);
        for (std::size_t index = 0; index < count; ++index)
            inputs[client][index] = static_cast<float>(static_cast<int>((index + client * 17U) % 4093U) - 2046) / 8.0F;
    }
    std::array<std::thread, clients> workers;
    for (std::size_t client = 0; client < clients; ++client) {
        workers[client] = std::thread([&, client] {
            statuses[client] = pernix::Quantizer<pernix::backend::AVX2, 32, float>::quantize(inputs[client], 4.0F, avx2_outputs[client]);
        });
    }
    for (auto& worker : workers)
        worker.join();
    for (std::size_t client = 0; client < clients; ++client) {
        ASSERT_EQ(statuses[client], PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, float>::quantize(inputs[client], 4.0F, scalar_outputs[client])),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(avx2_outputs[client], scalar_outputs[client]);
    }
}

TEST(Avx2StageTest, PolicyCallsRejectUnavailableBackendBeforeTouchingOutput) {
#if !defined(PERNIX_BUILD_X86_AVX2_STAGES)
    std::array<float, 8> float_input{};
    std::array<i32, 8> quantized{};
    quantized.fill(0x12345678);
    const pernix::execution::OpenMP policy{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX2, 8, float>::quantize(float_input, 1.0F, quantized, policy)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_EQ(quantized,
              (std::array<i32, 8>{0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678}));
#elif !defined(PERNIX_BUILD_X86_BMI2_STAGES)
    if (pernix::detail::backend_available<pernix::backend::AVX2>()) {
        constexpr unsigned bits           = 12;
        constexpr std::size_t block_bytes = 64;
        using Layout                      = pernix::detail::BlockLayout<bits, block_bytes>;
        using Avx2Bmi2Compressor = pernix::StagedCompressor<pernix::backend::AVX2, pernix::backend::BMI2, pernix::ScalarQuantizationPolicy,
                                                            pernix::ScalarPackingPolicy, bits, block_bytes, float>;
        using Bmi2Avx2Decompressor = pernix::StagedDecompressor<pernix::backend::BMI2, pernix::backend::AVX2, pernix::ScalarUnpackingPolicy,
                                                                pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
        std::array<float, Layout::values> float_input{};
        std::array<u8, block_bytes> packed_output{};
        packed_output.fill(0xa5U);
        EXPECT_EQ(Avx2Bmi2Compressor::compress(float_input, 1.0F, packed_output), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_TRUE(std::all_of(packed_output.begin(), packed_output.end(), [](const u8 value) { return value == 0xa5U; }));

        std::array<u8, block_bytes> packed_input{};
        std::array<float, Layout::values> float_output{};
        float_output.fill(-91.0F);
        EXPECT_EQ(Bmi2Avx2Decompressor::decompress(packed_input, 1.0F, float_output, true), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_TRUE(std::all_of(float_output.begin(), float_output.end(), [](const float value) { return value == -91.0F; }));
    }
#endif
}
