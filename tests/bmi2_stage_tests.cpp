#include <pernix/pernix.hpp>

#include <validation/oracle.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace {
template <unsigned Bits, std::size_t BlockBytes>
void verify_bmi2_pack_unpack_configuration() {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using SignedPacker = pernix::Packer<pernix::backend::BMI2, Bits, BlockBytes, pernix::detail::SignedQuantizedValue>;
    using RawPacker = pernix::Packer<pernix::backend::BMI2, Bits, BlockBytes, pernix::detail::RawPackedValue>;
    using Unpacker = pernix::Unpacker<pernix::backend::BMI2, Bits, BlockBytes>;
    constexpr u32 blocks = 3;
    const std::size_t values_count = Layout::values * blocks;
    const std::size_t bytes_count = BlockBytes * blocks;
    std::vector<u32> raw(values_count);
    std::vector<i32> signed_values(values_count);
    std::vector<u8> expected(bytes_count), signed_packed(bytes_count), raw_packed(bytes_count), kernel_packed(bytes_count);
    std::vector<u32> expected_unpacked(values_count), actual_unpacked(values_count), kernel_unpacked(values_count);
    for (std::size_t index = 0; index < values_count; ++index) {
        raw[index] = static_cast<u32>(index * 0x9e3779b9U + Bits * 0x85ebca6bU + BlockBytes);
        signed_values[index] = std::bit_cast<i32>(raw[index]);
    }

    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, blocks, expected_unpacked));

    ASSERT_EQ(SignedPacker::pack_blocks(signed_values, signed_packed, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(RawPacker::pack_blocks(raw, raw_packed, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(signed_packed, expected);
    EXPECT_EQ(raw_packed, expected);

    pernix::detail::backend_implementation<pernix::backend::BMI2>::template pack_blocks_unchecked<Bits, BlockBytes>(
        std::span<const u32>(raw), std::span<u8>(kernel_packed), blocks);
    EXPECT_EQ(kernel_packed, expected);

    ASSERT_EQ(Unpacker::unpack_blocks(expected, actual_unpacked, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(actual_unpacked, expected_unpacked);
    pernix::detail::backend_implementation<pernix::backend::BMI2>::template unpack_blocks_unchecked<Bits, BlockBytes>(
        std::span<const u8>(expected), std::span<u32>(kernel_unpacked), blocks);
    EXPECT_EQ(kernel_unpacked, expected_unpacked);

    std::vector<u8> single_packed(BlockBytes);
    std::vector<u32> single_unpacked(Layout::values);
    ASSERT_EQ(SignedPacker::pack(std::span<const i32>(signed_values).first(Layout::values), single_packed), PERNIX_STATUS_OK);
    EXPECT_EQ(single_packed, std::vector<u8>(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(BlockBytes)));
    ASSERT_EQ(Unpacker::unpack(single_packed, single_unpacked), PERNIX_STATUS_OK);
    EXPECT_EQ(single_unpacked, std::vector<u32>(expected_unpacked.begin(),
                                               expected_unpacked.begin() + static_cast<std::ptrdiff_t>(Layout::values)));

    if (pernix::execution::openmp_available()) {
        const auto policy = pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
        std::fill(signed_packed.begin(), signed_packed.end(), u8{0});
        std::fill(raw_packed.begin(), raw_packed.end(), u8{0});
        std::fill(actual_unpacked.begin(), actual_unpacked.end(), u32{0});
        ASSERT_EQ(SignedPacker::pack_blocks(signed_values, signed_packed, blocks, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(signed_packed, expected);
        ASSERT_EQ(RawPacker::pack_blocks(raw, raw_packed, blocks, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(raw_packed, expected);
        ASSERT_EQ(Unpacker::unpack_blocks(expected, actual_unpacked, blocks, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(actual_unpacked, expected_unpacked);
    }
}

template <std::size_t BlockBytes, std::size_t... WidthIndices>
void verify_bmi2_widths(std::index_sequence<WidthIndices...>) {
    (verify_bmi2_pack_unpack_configuration<static_cast<unsigned>(WidthIndices + 1U), BlockBytes>(), ...);
}

template <std::size_t... BlockIndices>
void verify_bmi2_matrix(std::index_sequence<BlockIndices...>) {
    constexpr std::array<std::size_t, 5> block_sizes{64, 128, 256, 512, 1024};
    (verify_bmi2_widths<block_sizes[BlockIndices]>(std::make_index_sequence<32>{}), ...);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
void verify_mixed_pipeline() {
    using Pipeline = pernix::Pipeline<pernix::backend::Scalar, Bits, BlockBytes, FloatT,
                                      pernix::backend::Scalar, pernix::backend::BMI2,
                                      pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                      pernix::backend::BMI2, pernix::backend::Scalar,
                                      pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    constexpr u32 blocks = 3;
    const std::size_t values_count = Layout::values * blocks;
    std::vector<FloatT> input(values_count), signed_output(values_count), unsigned_output(values_count), expected_signed(values_count),
        expected_unsigned(values_count);
    std::vector<u8> packed(BlockBytes * blocks), expected_packed(BlockBytes * blocks);
    for (std::size_t index = 0; index < values_count; ++index) {
        const int centered = static_cast<int>(index % 31U) - 15;
        input[index] = static_cast<FloatT>(centered) / static_cast<FloatT>(8);
    }
    ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, Bits, BlockBytes, static_cast<FloatT>(4), expected_packed));
    ASSERT_EQ(Pipeline::StagedCompressor::compress_blocks(input, static_cast<FloatT>(4), packed, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_packed);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected_packed, Bits, BlockBytes, blocks,
                                                               static_cast<FloatT>(0.25), true, expected_signed));
    ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected_packed, Bits, BlockBytes, blocks,
                                                               static_cast<FloatT>(0.25), false, expected_unsigned));
    ASSERT_EQ(Pipeline::StagedDecompressor::decompress_blocks(packed, static_cast<FloatT>(0.25), signed_output, blocks, true),
              PERNIX_STATUS_OK);
    ASSERT_EQ(Pipeline::StagedDecompressor::decompress_blocks(packed, static_cast<FloatT>(0.25), unsigned_output, blocks, false),
              PERNIX_STATUS_OK);
    EXPECT_EQ(signed_output, expected_signed);
    EXPECT_EQ(unsigned_output, expected_unsigned);

    if (pernix::execution::openmp_available()) {
        const auto policy = pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
        ASSERT_EQ(Pipeline::StagedCompressor::compress_blocks(input, static_cast<FloatT>(4), packed, blocks, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(packed, expected_packed);
        ASSERT_EQ(Pipeline::StagedDecompressor::decompress_blocks(packed, static_cast<FloatT>(0.25), signed_output, blocks, true, policy),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(signed_output, expected_signed);
        ASSERT_EQ(Pipeline::StagedDecompressor::decompress_blocks(packed, static_cast<FloatT>(0.25), unsigned_output, blocks, false,
                                                                   policy), PERNIX_STATUS_OK);
        EXPECT_EQ(unsigned_output, expected_unsigned);
    }
}

template <std::size_t BlockBytes, typename FloatT, std::size_t... WidthIndices>
void verify_mixed_pipeline_widths(std::index_sequence<WidthIndices...>) {
    constexpr std::array<unsigned, 10> widths{1, 7, 8, 9, 12, 16, 24, 25, 31, 32};
    (verify_mixed_pipeline<widths[WidthIndices], BlockBytes, FloatT>(), ...);
}
}  // namespace

TEST(Bmi2StageTest, RegistryRequiresBmi2WithoutAvx2) {
    using namespace pernix::internal::dispatch_registry;
    const auto* descriptor = find_stage_backend(StageBackend::X86Bmi2);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->required_cpu_features, CpuBmi2);
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    EXPECT_TRUE(descriptor->compiled);
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 32, 1024, StageSignedI32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageUnpacking, 1, 64, StageRawU32, true, true));
    pernix::internal::CpuFeatures bmi2_only{};
    bmi2_only.bmi2 = true;
    EXPECT_TRUE(stage_runtime_supported(*descriptor, bmi2_only));
    bmi2_only.bmi2 = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, bmi2_only));
#else
    EXPECT_FALSE(descriptor->compiled);
    EXPECT_FALSE(supports_stage_operation(*descriptor, StagePacking, 32, 1024, StageSignedI32, true, true));
#endif
}

TEST(Bmi2StageTest, UncompiledStageReturnsUnsupportedImplementation) {
#if !defined(PERNIX_BUILD_X86_BMI2_STAGES)
    EXPECT_FALSE(pernix::detail::backend_available<pernix::backend::BMI2>());
    std::array<i32, 64> values{};
    std::array<u8, 64> packed{};
    EXPECT_EQ((pernix::Packer<pernix::backend::BMI2, 8, 64, i32>::pack(values, packed)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    std::array<u32, 64> unpacked{};
    EXPECT_EQ((pernix::Unpacker<pernix::backend::BMI2, 8, 64>::unpack(packed, unpacked)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
#endif
}

TEST(Bmi2StageTest, PackAndUnpackMatchIndependentOracleForEveryWidthAndBlockSize) {
    if (!pernix::detail::backend_available<pernix::backend::BMI2>()) GTEST_SKIP() << "BMI2 stage unavailable";
    verify_bmi2_matrix(std::make_index_sequence<5>{});
}

TEST(Bmi2StageTest, ScalarAndBmi2MixedPipelinesCoverTypesAndSignModes) {
    if (!pernix::detail::backend_available<pernix::backend::BMI2>()) GTEST_SKIP() << "BMI2 stage unavailable";
    verify_mixed_pipeline_widths<64, float>(std::make_index_sequence<10>{});
    verify_mixed_pipeline_widths<256, float>(std::make_index_sequence<10>{});
    verify_mixed_pipeline_widths<64, double>(std::make_index_sequence<10>{});
    verify_mixed_pipeline_widths<256, double>(std::make_index_sequence<10>{});
}
