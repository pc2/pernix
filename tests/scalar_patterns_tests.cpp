#include <pernix/pernix.hpp>
#include <validation/oracle.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {
template<unsigned Bits, std::size_t Bytes>
void check_patterns() {
    constexpr std::size_t count = Bytes * 8 / Bits;
    constexpr std::uint32_t mask = pernix::validation::raw_value_mask(Bits);
    using Packer = pernix::Packer<pernix::backend::Scalar, Bits, Bytes>;
    using Unpacker = pernix::Unpacker<pernix::backend::Scalar, Bits, Bytes>;
    std::vector<std::uint32_t> input(count), actual(count);
    std::vector<std::uint8_t> expected(Bytes), guarded(Bytes + 2, 0xa5);
    for (unsigned pattern = 0; pattern < 6; ++pattern) {
        SCOPED_TRACE(::testing::Message() << "bits=" << Bits << " bytes=" << Bytes << " pattern=" << pattern);
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t bit = std::uint32_t{1} << (i % Bits);
            switch (pattern) {
                case 0: input[i] = 0; break;
                case 1: input[i] = mask; break;
                case 2: input[i] = (i % 2 ? 0x55555555U : 0xaaaaaaaaU) & mask; break;
                case 3: input[i] = bit; break;
                case 4: input[i] = mask ^ bit; break;
                default: input[i] = static_cast<std::uint32_t>((i + 1U) * 2654435761U) & mask; break;
            }
        }
        ASSERT_TRUE(pernix::validation::pack_raw_values(input, Bits, Bytes, expected));
        std::fill(guarded.begin(), guarded.end(), 0xa5);
        const std::span<std::uint8_t> output(guarded.data() + 1, Bytes);
        ASSERT_EQ(Packer::pack(input, output), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(output.begin(), output.end(), expected.begin()));
        EXPECT_EQ(guarded.front(), 0xa5U);
        EXPECT_EQ(guarded.back(), 0xa5U);
        // Decode the independent oracle bytes, not the production packer output.
        ASSERT_EQ(Unpacker::unpack(expected, actual), PERNIX_STATUS_OK);
        EXPECT_EQ(actual, input);
    }
}
template<unsigned Bits> void check_width() {
    check_patterns<Bits,64>(); check_patterns<Bits,128>(); check_patterns<Bits,256>();
    check_patterns<Bits,512>(); check_patterns<Bits,1024>();
}
template<std::size_t... I> void check_widths(std::index_sequence<I...>) { (check_width<I+1>(), ...); }
}

TEST(ScalarPatternsTest, PackedAndIndependentUnpackedPatternsAcrossLayouts) {
    check_widths(std::make_index_sequence<32>{});
}

TEST(ScalarQuantizationTest, AdjacentTiesAndSubnormalValues) {
    const float half = 0.5F;
    const std::array<float, 6> input{std::nextafter(half, 0.0F), half, std::nextafter(half, 1.0F),
                                     std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(), -half};
    std::array<i32, 6> output{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, float>::quantize(input, 1.0F, output)), PERNIX_STATUS_OK);
    EXPECT_EQ((output), (std::array<i32, 6>{0, 0, 1, 0, 0, 0}));

    const double double_half = 0.5;
    const std::array<double, 6> double_input{std::nextafter(double_half, 0.0), double_half, std::nextafter(double_half, 1.0),
                                             std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
                                             -double_half};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 8, double>::quantize(double_input, 1.0, output)), PERNIX_STATUS_OK);
    EXPECT_EQ((output), (std::array<i32, 6>{0, 0, 1, 0, 0, 0}));
}
