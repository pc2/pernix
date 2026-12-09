#include <pernix/pernix.hpp>

#include <algorithm>
#include <span>
#include <vector>

#include <gtest/gtest.h>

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
    }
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
