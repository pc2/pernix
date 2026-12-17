#include <pernix/pernix.hpp>

#include <validation/oracle.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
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
    for (unsigned pattern = 0; pattern < 8; ++pattern) {
        SCOPED_TRACE(::testing::Message() << "bits=" << Bits << " block_bytes=" << BlockBytes << " pattern=" << pattern);
        for (std::size_t index = 0; index < values_count; ++index) {
            const u32 walking_bit = u32{1} << (index % 32U);
            switch (pattern) {
                case 0: raw[index] = 0; break;
                case 1: raw[index] = std::numeric_limits<u32>::max(); break;
                case 2: raw[index] = u32{1} << 31U; break;
                case 3: raw[index] = static_cast<u32>(std::numeric_limits<i32>::max()); break;
                case 4: raw[index] = index % 2U == 0U ? 0xaaaaaaaaU : 0x55555555U; break;
                case 5: raw[index] = walking_bit; break;
                case 6: raw[index] = ~walking_bit; break;
                default: {
                    u64 random = static_cast<u64>(index) + 0x9e3779b97f4a7c15ULL + Bits * 0x85ebca6bULL + BlockBytes;
                    random = (random ^ (random >> 30U)) * 0xbf58476d1ce4e5b9ULL;
                    random = (random ^ (random >> 27U)) * 0x94d049bb133111ebULL;
                    raw[index] = static_cast<u32>(random ^ (random >> 31U));
                    break;
                }
            }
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
    }

    std::vector<u8> guarded_packed(bytes_count + 2U, 0xa5U);
    const std::span<u8> unaligned_output(guarded_packed.data() + 1U, bytes_count);
    ASSERT_EQ(SignedPacker::pack_blocks(signed_values, unaligned_output, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(unaligned_output.begin(), unaligned_output.end(), expected.begin()));
    EXPECT_EQ(guarded_packed.front(), 0xa5U);
    EXPECT_EQ(guarded_packed.back(), 0xa5U);

    std::vector<u8> guarded_input(bytes_count + 2U, 0xa5U);
    std::copy(expected.begin(), expected.end(), guarded_input.begin() + 1);
    std::vector<u32> guarded_values(values_count + 2U, 0xdeadbeefU);
    const std::span<const u8> unaligned_input(guarded_input.data() + 1U, bytes_count);
    const std::span<u32> guarded_output(guarded_values.data() + 1U, values_count);
    ASSERT_EQ(Unpacker::unpack_blocks(unaligned_input, guarded_output, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(guarded_output.begin(), guarded_output.end(), expected_unpacked.begin()));
    EXPECT_EQ(guarded_input.front(), 0xa5U);
    EXPECT_EQ(guarded_input.back(), 0xa5U);
    EXPECT_EQ(guarded_values.front(), 0xdeadbeefU);
    EXPECT_EQ(guarded_values.back(), 0xdeadbeefU);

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
    EXPECT_EQ(descriptor->capabilities.common.required_cpu_features, CpuBmi2);
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    EXPECT_TRUE(descriptor->capabilities.common.compiled);
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 32, 1024, StageSignedI32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageUnpacking, 1, 64, StageRawU32, true, true));
    pernix::internal::CpuFeatures bmi2_only{};
    bmi2_only.bmi2 = true;
    EXPECT_TRUE(stage_runtime_supported(*descriptor, bmi2_only));
    bmi2_only.bmi2 = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, bmi2_only));
#else
    EXPECT_FALSE(descriptor->capabilities.common.compiled);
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

TEST(Bmi2StageTest, InvalidBatchSizesLeaveDestinationCanariesUntouched) {
    if (!pernix::detail::backend_available<pernix::backend::BMI2>()) GTEST_SKIP() << "BMI2 stage unavailable";
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr u32 blocks = 3;
    constexpr std::size_t value_count = pernix::detail::BlockLayout<bits, block_bytes>::values * blocks;
    constexpr std::size_t byte_count = block_bytes * blocks;
    std::vector<i32> values(value_count, -1);
    std::vector<u8> short_output(byte_count + 2U, 0xa5U);
    const std::span<u8> undersized_output(short_output.data() + 1U, byte_count - 1U);
    EXPECT_EQ((pernix::Packer<pernix::backend::BMI2, bits, block_bytes, i32>::pack_blocks(values, undersized_output, blocks)),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(std::all_of(short_output.begin(), short_output.end(), [](u8 value) { return value == 0xa5U; }));

    std::vector<u8> short_input(byte_count + 2U, 0);
    const std::span<const u8> undersized_input(short_input.data() + 1U, byte_count - 1U);
    std::vector<u32> output(value_count + 2U, 0xdeadbeefU);
    const std::span<u32> guarded_output(output.data() + 1U, value_count);
    EXPECT_EQ((pernix::Unpacker<pernix::backend::BMI2, bits, block_bytes>::unpack_blocks(undersized_input, guarded_output, blocks)),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](u32 value) { return value == 0xdeadbeefU; }));
}
