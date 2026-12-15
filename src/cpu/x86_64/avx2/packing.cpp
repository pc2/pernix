#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "register_primitives.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits>
void pack_impl(const void* input, const std::size_t value_count, const std::span<u8> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    std::fill(output.begin(), output.end(), u8{0});

    const auto* input_bytes  = static_cast<const u8*>(input);
    const std::size_t groups = value_count / 8U;
    for (std::size_t group = 0; group < groups; ++group) {
        __m256i values;
        std::memcpy(&values, input_bytes + group * 32U, sizeof(values));
        pack_group_register<Bits>(values, output.data() + group * Bits);
    }

    const std::size_t tail_values = value_count - groups * 8U;
    if (tail_values != 0U) {
        std::array<detail::RawPackedValue, 7> tail{};
        std::memcpy(tail.data(), input_bytes + groups * 32U, tail_values * sizeof(detail::RawPackedValue));
        detail::scalar::pack_values_unchecked<Bits>(std::span<const detail::RawPackedValue>(tail.data(), tail_values),
                                                    output.subspan(groups * Bits));
    }
}
}  // namespace

template <unsigned Bits>
void pack_group_register(const __m256i values, u8* output) noexcept {
    composition::pack_avx2_register<Bits>(values, output);
}

template <unsigned Bits, typename IntegerT>
void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>);
    pack_impl<Bits>(input.data(), input.size(), output);
}

#define PERNIX_AVX2_INSTANTIATE_PACK(BITS)                                                                          \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(std::span<const detail::SignedQuantizedValue>, \
                                                                     std::span<u8>) noexcept;                       \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_AVX2_INSTANTIATE_PACK(1);
PERNIX_AVX2_INSTANTIATE_PACK(2);
PERNIX_AVX2_INSTANTIATE_PACK(3);
PERNIX_AVX2_INSTANTIATE_PACK(4);
PERNIX_AVX2_INSTANTIATE_PACK(5);
PERNIX_AVX2_INSTANTIATE_PACK(6);
PERNIX_AVX2_INSTANTIATE_PACK(7);
PERNIX_AVX2_INSTANTIATE_PACK(8);
PERNIX_AVX2_INSTANTIATE_PACK(9);
PERNIX_AVX2_INSTANTIATE_PACK(10);
PERNIX_AVX2_INSTANTIATE_PACK(11);
PERNIX_AVX2_INSTANTIATE_PACK(12);
PERNIX_AVX2_INSTANTIATE_PACK(13);
PERNIX_AVX2_INSTANTIATE_PACK(14);
PERNIX_AVX2_INSTANTIATE_PACK(15);
PERNIX_AVX2_INSTANTIATE_PACK(16);
PERNIX_AVX2_INSTANTIATE_PACK(17);
PERNIX_AVX2_INSTANTIATE_PACK(18);
PERNIX_AVX2_INSTANTIATE_PACK(19);
PERNIX_AVX2_INSTANTIATE_PACK(20);
PERNIX_AVX2_INSTANTIATE_PACK(21);
PERNIX_AVX2_INSTANTIATE_PACK(22);
PERNIX_AVX2_INSTANTIATE_PACK(23);
PERNIX_AVX2_INSTANTIATE_PACK(24);
PERNIX_AVX2_INSTANTIATE_PACK(25);
PERNIX_AVX2_INSTANTIATE_PACK(26);
PERNIX_AVX2_INSTANTIATE_PACK(27);
PERNIX_AVX2_INSTANTIATE_PACK(28);
PERNIX_AVX2_INSTANTIATE_PACK(29);
PERNIX_AVX2_INSTANTIATE_PACK(30);
PERNIX_AVX2_INSTANTIATE_PACK(31);
PERNIX_AVX2_INSTANTIATE_PACK(32);
#undef PERNIX_AVX2_INSTANTIATE_PACK

#define PERNIX_AVX2_INSTANTIATE_PACK_GROUP(BITS) template void pack_group_register<BITS>(__m256i, u8*) noexcept
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(1);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(2);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(3);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(4);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(5);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(6);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(7);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(8);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(9);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(10);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(11);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(12);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(13);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(14);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(15);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(16);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(17);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(18);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(19);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(20);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(21);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(22);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(23);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(24);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(25);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(26);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(27);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(28);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(29);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(30);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(31);
PERNIX_AVX2_INSTANTIATE_PACK_GROUP(32);
#undef PERNIX_AVX2_INSTANTIATE_PACK_GROUP
}  // namespace pernix::internal::avx2_stage
