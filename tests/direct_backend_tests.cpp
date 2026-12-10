#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace pernix::backend {
struct TestQuantizationBackend {};
struct TestPackingBackend {};
}  // namespace pernix::backend

namespace pernix::detail {
template <>
struct backend_implementation<backend::TestQuantizationBackend> : backend_implementation<backend::Scalar> {};

template <>
struct backend_implementation<backend::TestPackingBackend> : backend_implementation<backend::Scalar> {};
}  // namespace pernix::detail

namespace {
template <typename FloatT, u8 Bits, u32 BlockBytes>
void compare_direct_scalar_with_runtime(pernix::Dispatcher& runtime) {
    using Encoder                    = pernix::Compressor<pernix::backend::Scalar, Bits, BlockBytes, FloatT>;
    using Decoder                    = pernix::Decompressor<pernix::backend::Scalar, Bits, BlockBytes, FloatT>;
    constexpr usize values_per_block = Encoder::layout_type::values;
    constexpr u32 blocks             = 3;

    std::vector<FloatT> input(values_per_block * blocks);
    for (usize i = 0; i < input.size(); ++i) {
        const auto signed_value = static_cast<int>((i * 37U) % 181U) - 90;
        input[i]                = static_cast<FloatT>(signed_value) / FloatT{7};
    }

    using Stages = pernix::Pipeline<pernix::backend::Scalar, Bits, BlockBytes, FloatT, pernix::backend::TestQuantizationBackend,
                                    pernix::backend::TestPackingBackend, pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                    pernix::backend::TestPackingBackend, pernix::backend::TestQuantizationBackend>;
    using StagedEncoder = typename Stages::StagedCompressor;
    using StagedDecoder = typename Stages::StagedDecompressor;
    static_assert(std::is_same_v<typename StagedEncoder::quantization_backend_type, pernix::backend::TestQuantizationBackend>);
    static_assert(std::is_same_v<typename StagedEncoder::packing_backend_type, pernix::backend::TestPackingBackend>);
    static_assert(std::is_same_v<typename StagedDecoder::unpacking_backend_type, pernix::backend::TestPackingBackend>);
    static_assert(std::is_same_v<typename StagedDecoder::dequantization_backend_type, pernix::backend::TestQuantizationBackend>);

    SCOPED_TRACE(::testing::Message() << "backend=scalar, bit_width=" << static_cast<unsigned>(Bits) << ", block_size=" << BlockBytes
                                      << ", float_type=" << (std::is_same_v<FloatT, float> ? "f32" : "f64"));

    std::vector<u8> direct_single(BlockBytes);
    std::vector<u8> runtime_single(BlockBytes);
    ASSERT_EQ(Encoder::compress(std::span<const FloatT>(input.data(), values_per_block), FloatT{4}, direct_single), PERNIX_STATUS_OK);
    ASSERT_EQ(runtime.compress_block(Bits, BlockBytes, std::span<const FloatT>(input.data(), values_per_block), FloatT{4},
                                     std::span<u8>(runtime_single)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(direct_single, runtime_single);

    std::vector<u8> direct_packed(static_cast<usize>(BlockBytes) * blocks);
    std::vector<u8> runtime_packed(direct_packed.size());
    ASSERT_EQ(Encoder::compress_blocks(input, FloatT{4}, direct_packed, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(runtime.compress_blocks(Bits, BlockBytes, std::span<const FloatT>(input), FloatT{4}, std::span<u8>(runtime_packed), blocks),
              PERNIX_STATUS_OK);
    EXPECT_EQ(direct_packed, runtime_packed);

    std::vector<u8> staged_packed(direct_packed.size());
    ASSERT_EQ(StagedEncoder::compress_blocks(input, FloatT{4}, staged_packed, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(staged_packed, direct_packed);

    std::vector<pernix::detail::SignedQuantizedValue> quantized(values_per_block);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::TestQuantizationBackend, Bits, FloatT>::quantize(
                   std::span<const FloatT>(input.data(), values_per_block), FloatT{4}, quantized)),
              PERNIX_STATUS_OK);
    std::vector<u8> unaligned_storage(BlockBytes + 2U, 0xa5U);
    const std::span<u8> staged_operation_bytes(unaligned_storage.data() + 1U, BlockBytes);
    ASSERT_EQ((pernix::Packer<pernix::backend::TestPackingBackend, Bits, BlockBytes,
                              pernix::detail::SignedQuantizedValue>::pack(quantized, staged_operation_bytes)),
              PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(staged_operation_bytes.begin(), staged_operation_bytes.end(), direct_single.begin()));
    EXPECT_EQ(unaligned_storage.front(), 0xa5U);
    EXPECT_EQ(unaligned_storage.back(), 0xa5U);

    std::vector<pernix::detail::RawPackedValue> unpacked(values_per_block);
    const std::span<const u8> unaligned_input(unaligned_storage.data() + 1U, BlockBytes);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::TestPackingBackend, Bits, BlockBytes>::unpack(unaligned_input, unpacked)),
              PERNIX_STATUS_OK);
    for (usize index = 0; index < values_per_block; ++index) {
        EXPECT_EQ(unpacked[index], static_cast<u32>(quantized[index]) & pernix::detail::bit_mask<Bits>()) << "element=" << index;
    }

    for (const bool sign_values : {true, false}) {
        std::vector<FloatT> direct_single_output(values_per_block);
        std::vector<FloatT> runtime_single_output(values_per_block);
        ASSERT_EQ(Decoder::decompress(direct_single, FloatT{0.25}, direct_single_output, sign_values), PERNIX_STATUS_OK);
        ASSERT_EQ(runtime.decompress_block(Bits, BlockBytes, std::span<const u8>(runtime_single), FloatT{0.25},
                                           std::span<FloatT>(runtime_single_output), sign_values),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(direct_single_output, runtime_single_output);

        std::vector<FloatT> direct_output(values_per_block * blocks);
        std::vector<FloatT> runtime_output(direct_output.size());
        ASSERT_EQ(Decoder::decompress_blocks(direct_packed, FloatT{0.25}, direct_output, blocks, sign_values), PERNIX_STATUS_OK);
        ASSERT_EQ(runtime.decompress_blocks(Bits, BlockBytes, std::span<const u8>(runtime_packed), FloatT{0.25},
                                            std::span<FloatT>(runtime_output), blocks, sign_values),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(direct_output, runtime_output);

        std::vector<FloatT> staged_output(values_per_block * blocks);
        ASSERT_EQ(StagedDecoder::decompress_blocks(staged_packed, FloatT{0.25}, staged_output, blocks, sign_values), PERNIX_STATUS_OK);
        EXPECT_EQ(staged_output, direct_output);
    }

    std::vector<FloatT> stage_dequantized(values_per_block);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::TestQuantizationBackend, Bits, FloatT>::template dequantize<
                   pernix::detail::SignedQuantizedValue>(quantized, FloatT{0.25}, stage_dequantized)),
              PERNIX_STATUS_OK);
    std::vector<FloatT> fused_dequantized(values_per_block);
    ASSERT_EQ(Decoder::decompress(direct_single, FloatT{0.25}, fused_dequantized, true), PERNIX_STATUS_OK);
    EXPECT_EQ(stage_dequantized, fused_dequantized);

    std::vector<FloatT> unsigned_dequantized(values_per_block);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::TestQuantizationBackend, Bits, FloatT>::template dequantize<
                   pernix::detail::RawPackedValue>(unpacked, FloatT{0.25}, unsigned_dequantized)),
              PERNIX_STATUS_OK);
    std::vector<FloatT> fused_unsigned_dequantized(values_per_block);
    ASSERT_EQ(Decoder::decompress(direct_single, FloatT{0.25}, fused_unsigned_dequantized, false), PERNIX_STATUS_OK);
    EXPECT_EQ(unsigned_dequantized, fused_unsigned_dequantized);
}

template <typename FloatT, u32 BlockBytes, u8 Bits = 1>
void compare_all_widths(pernix::Dispatcher& runtime) {
    compare_direct_scalar_with_runtime<FloatT, Bits, BlockBytes>(runtime);
    if constexpr (Bits < pernix::detail::max_bit_width) {
        compare_all_widths<FloatT, BlockBytes, static_cast<u8>(Bits + 1U)>(runtime);
    }
}

template <typename FloatT>
void compare_all_layouts() {
    pernix::Dispatcher runtime;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, runtime), PERNIX_STATUS_OK);

    compare_all_widths<FloatT, 64>(runtime);
    compare_all_widths<FloatT, 128>(runtime);
    compare_all_widths<FloatT, 256>(runtime);
    compare_all_widths<FloatT, 512>(runtime);
    compare_all_widths<FloatT, 1024>(runtime);
}
}  // namespace

TEST(DirectBackendTest, ScalarF32MatchesRuntimeAcrossLayouts) {
    compare_all_layouts<float>();
}

TEST(DirectBackendTest, ScalarF64MatchesRuntimeAcrossLayouts) {
    compare_all_layouts<double>();
}

TEST(ScalarIntegerRepresentationTest, WidthMasksAndSignExtensionCoverFullIntegerRange) {
    EXPECT_EQ(pernix::detail::bit_mask<1>(), 1U);
    EXPECT_EQ(pernix::detail::bit_mask<31>(), 0x7fffffffU);
    EXPECT_EQ(pernix::detail::bit_mask<32>(), std::numeric_limits<u32>::max());
    EXPECT_EQ(pernix::detail::sign_extend<1>(1U), 1);
    EXPECT_EQ(pernix::detail::sign_extend<32>(0x80000000U), std::numeric_limits<i32>::min());
    EXPECT_EQ(pernix::detail::sign_extend<32>(std::numeric_limits<u32>::max()), -1);
    EXPECT_EQ(pernix::detail::sign_extend<31>(0x7fffffffU), -1);
}

TEST(ScalarQuantizationTest, UsesRoundingModeAndSaturatesSpecialValues) {
    const int original_rounding = std::fegetround();
    ASSERT_NE(original_rounding, -1);
    std::array<float, 4> ties{0.5F, 1.5F, -0.5F, -1.5F};
    std::array<i32, 4> quantized{};

    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, float>::quantize(ties, 1.0F, quantized)), PERNIX_STATUS_OK);
    EXPECT_EQ((quantized), (std::array<i32, 4>{0, 2, 0, -2}));

    ASSERT_EQ(std::fesetround(FE_DOWNWARD), 0);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, float>::quantize(ties, 1.0F, quantized)), PERNIX_STATUS_OK);
    EXPECT_EQ((quantized), (std::array<i32, 4>{0, 1, -1, -2}));

    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, float>::quantize(ties, 1.0F, quantized)), PERNIX_STATUS_OK);
    EXPECT_EQ((quantized), (std::array<i32, 4>{1, 2, 0, -1}));

    ASSERT_EQ(std::fesetround(FE_TOWARDZERO), 0);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, float>::quantize(ties, 1.0F, quantized)), PERNIX_STATUS_OK);
    EXPECT_EQ((quantized), (std::array<i32, 4>{0, 1, 0, -1}));
    ASSERT_EQ(std::fesetround(original_rounding), 0);

    const std::array<float, 3> special_values{std::numeric_limits<float>::quiet_NaN(),
                                              std::numeric_limits<float>::infinity(),
                                              -std::numeric_limits<float>::infinity()};
    std::array<i32, 3> full_width{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, float>::quantize(special_values, 1.0F, full_width)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(full_width[0], 0);
    EXPECT_EQ(full_width[1], std::numeric_limits<i32>::max());
    EXPECT_EQ(full_width[2], std::numeric_limits<i32>::min());
}
