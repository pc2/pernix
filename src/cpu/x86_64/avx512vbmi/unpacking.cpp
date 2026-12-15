#include <pernix/backend/avx512vbmi.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "register_primitives.hpp"
#include "register_compose.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <span>

namespace pernix::internal::avx512vbmi_stage {
namespace {
[[maybe_unused]] constexpr __mmask64 low_byte_mask(const unsigned count) noexcept {
    return count >= 64U ? ~__mmask64{0} : static_cast<__mmask64>((u64{1} << count) - 1U);
}

template <unsigned Bits>
consteval std::array<u8, 64> unpack_window_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value) {
        const unsigned first_byte = value * Bits / 8U;
        for (unsigned byte = 0; byte < 4U; ++byte) {
            indices[value * 4U + byte] = static_cast<u8>(first_byte + byte);
        }
    }
    return indices;
}

template <unsigned Bits>
consteval std::array<u32, 16> unpack_bit_offsets() {
    std::array<u32, 16> shifts{};
    for (unsigned value = 0; value < 16U; ++value) shifts[value] = (value * Bits) % 8U;
    return shifts;
}

template <unsigned Bits>
consteval std::array<u8, 64> unpack_extra_byte_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value) {
        const unsigned extra_byte = value * Bits / 8U + 4U;
        for (unsigned byte = 0; byte < 4U; ++byte) indices[value * 4U + byte] = static_cast<u8>(extra_byte);
    }
    return indices;
}

template <unsigned Bits>
consteval std::array<u32, 16> unpack_extra_shifts() {
    std::array<u32, 16> shifts{};
    for (unsigned value = 0; value < 16U; ++value) shifts[value] = 32U - ((value * Bits) % 8U);
    return shifts;
}

[[maybe_unused]] consteval std::array<u8, 64> unpack_24_permutation_indices() {
    std::array<u8, 64> indices{};
    for (unsigned value = 0; value < 16U; ++value) {
        for (unsigned byte = 0; byte < 3U; ++byte) indices[value * 4U + byte] = static_cast<u8>(value * 3U + byte);
    }
    return indices;
}

template <unsigned Bits>
__m512i unpack_group(const u8* input) noexcept {
    constexpr unsigned packed_bytes = 2U * Bits;
    __m512i packed;
    if constexpr (Bits == 32U) {
        packed = _mm512_loadu_si512(input);
        return packed;
    } else {
        packed = _mm512_maskz_loadu_epi8(low_byte_mask(packed_bytes), input);
        if constexpr (Bits == 8U) {
            return _mm512_cvtepu8_epi32(_mm512_castsi512_si128(packed));
        } else if constexpr (Bits == 16U) {
            return _mm512_cvtepu16_epi32(_mm512_castsi512_si256(packed));
        } else if constexpr (Bits == 24U) {
            constexpr auto indices = unpack_24_permutation_indices();
            const __m512i control = _mm512_loadu_si512(indices.data());
            const __m512i unpacked_bytes = _mm512_permutexvar_epi8(control, packed);
            constexpr __mmask64 keep_mask = static_cast<__mmask64>(0x7777777777777777ULL);
            return _mm512_maskz_mov_epi8(keep_mask, unpacked_bytes);
        } else {
            constexpr auto window_indices = unpack_window_indices<Bits>();
            constexpr auto bit_offsets = unpack_bit_offsets<Bits>();
            constexpr auto extra_indices = unpack_extra_byte_indices<Bits>();
            constexpr auto extra_shifts = unpack_extra_shifts<Bits>();
            const __m512i window_control = _mm512_loadu_si512(window_indices.data());
            const __m512i offset_vector = _mm512_loadu_si512(bit_offsets.data());
            const __m512i extra_control = _mm512_loadu_si512(extra_indices.data());
            const __m512i extra_shift_vector = _mm512_loadu_si512(extra_shifts.data());
            const __m512i window_bytes = _mm512_permutexvar_epi8(window_control, packed);
            const __m512i shifted_window = _mm512_srlv_epi32(window_bytes, offset_vector);
            const __m512i extra_bytes = _mm512_permutexvar_epi8(extra_control, packed);
            constexpr __mmask64 extra_byte_mask = static_cast<__mmask64>(0x1111111111111111ULL);
            const __m512i extra_low_bytes = _mm512_maskz_mov_epi8(extra_byte_mask, extra_bytes);
            const __m512i high_bits = _mm512_sllv_epi32(extra_low_bytes, extra_shift_vector);
            const __m512i value_mask = _mm512_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>()));
            return _mm512_and_si512(_mm512_or_si512(shifted_window, high_bits), value_mask);
        }
    }
}

template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    const std::size_t value_count = output.size();
    const std::size_t groups = value_count / 16U;
    for (std::size_t group = 0; group < groups; ++group) {
        const __m512i values = unpack_group_register<Bits>(input, group * (2U * Bits));
        _mm512_storeu_si512(output.data() + group * 16U, values);
    }

    const std::size_t tail_values = value_count - groups * 16U;
    if (tail_values != 0U) {
        const std::size_t input_offset = groups * (2U * Bits);
        const std::size_t tail_bytes = (tail_values * Bits + 7U) / 8U;
        static_cast<void>(detail::scalar::unpack_values<Bits>(input.subspan(input_offset, tail_bytes),
                                                              output.subspan(groups * 16U, tail_values)));
    }
}
}  // namespace

template <unsigned Bits>
__m512i unpack_group_register(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    return composition::unpack_vbmi_register<Bits>(input, byte_offset);
}

template <unsigned Bits>
void unpack_unchecked(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    unpack_impl<Bits>(input, output);
}

#define PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(BITS) \
    template void unpack_unchecked<BITS>(std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(1);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(2);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(3);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(4);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(5);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(6);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(7);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(8);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(9);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(10);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(11);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(12);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(13);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(14);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(15);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(16);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(17);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(18);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(19);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(20);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(21);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(22);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(23);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(24);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(25);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(26);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(27);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(28);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(29);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(30);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(31);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK(32);
#undef PERNIX_AVX512VBMI_INSTANTIATE_UNPACK

#define PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(BITS) \
    template __m512i unpack_group_register<BITS>(std::span<const u8>, std::size_t) noexcept
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(1);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(2);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(3);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(4);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(5);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(6);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(7);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(8);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(9);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(10);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(11);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(12);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(13);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(14);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(15);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(16);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(17);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(18);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(19);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(20);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(21);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(22);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(23);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(24);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(25);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(26);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(27);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(28);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(29);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(30);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(31);
PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP(32);
#undef PERNIX_AVX512VBMI_INSTANTIATE_UNPACK_GROUP
}  // namespace pernix::internal::avx512vbmi_stage
