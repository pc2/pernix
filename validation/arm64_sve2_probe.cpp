#include <arm_sve.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>

#if defined(__linux__)
#include <pernix/detail/cpu_features.hpp>
#include <sys/auxv.h>
#endif

int main() {
#if defined(__linux__)
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    const std::size_t vector_bytes = svcntb();
    if ((hwcap & HWCAP_SVE) == 0UL || (hwcap2 & HWCAP2_SVE2) == 0UL || vector_bytes < 16U ||
        vector_bytes > 256U || vector_bytes % 16U != 0U) {
        std::cerr << "SVE2 capability check failed\n";
        return 2;
    }

    alignas(64) std::uint32_t first[64]{};
    alignas(64) std::uint32_t second[64]{};
    alignas(64) std::uint32_t indices[64]{};
    alignas(64) std::uint32_t table_indices[64]{};
    alignas(64) std::uint32_t gathered[64]{};
    alignas(64) std::uint32_t categories[6]{};
    const std::size_t lanes = svcntw();
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        first[lane] = static_cast<std::uint32_t>(1000U + lane);
        second[lane] = static_cast<std::uint32_t>(2000U + lane);
        indices[lane] = static_cast<std::uint32_t>((lane * 7U) % (2U * lanes));
    }
    const svbool_t pg32 = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(lanes));
    const svuint32_t a = svld1_u32(pg32, first);
    const svuint32_t b = svld1_u32(pg32, second);
    const svuint32x2_t table = svcreate2_u32(a, b);
    for (std::size_t lane = 0; lane < lanes; ++lane) table_indices[lane] = indices[lane];
    const svuint32_t spread_index = svld1_u32(pg32, table_indices);
    const svuint32_t spread_result = svtbl2_u32(table, spread_index);
    svst1_u32(pg32, gathered, spread_result);
    const svuint32_t narrowing_input = svld1_u32(pg32, indices);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        const std::size_t selected = indices[lane];
        const std::uint32_t expected = selected < lanes ? first[selected] : second[selected - lanes];
        if (gathered[lane] != expected) {
            std::cerr << "SVE2 TBL2 spread result mismatch at lane " << lane << '\n';
            return 3;
        }
    }

    categories[0] = 0U;
    categories[1] = static_cast<std::uint32_t>(lanes - 1U);
    categories[2] = static_cast<std::uint32_t>(lanes);
    categories[3] = static_cast<std::uint32_t>(2U * lanes - 1U);
    categories[4] = static_cast<std::uint32_t>(2U * lanes);
    categories[5] = UINT32_MAX;
    for (const std::uint32_t selected : categories) {
        for (std::size_t lane = 0; lane < lanes; ++lane) table_indices[lane] = selected;
        const svuint32_t index = svld1_u32(pg32, table_indices);
        const svuint32_t table_result = svtbl2_u32(table, index);
        const std::size_t active_lanes = lanes - 1U;
        const svbool_t active = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(active_lanes));
        const svuint32_t preserved = svsel_u32(active, table_result, svdup_n_u32(0xfacefeedU));
        svst1_u32(pg32, gathered, preserved);
        const std::uint32_t expected = selected < lanes
                                           ? first[selected]
                                           : selected < 2U * lanes ? second[selected - lanes] : 0U;
        for (std::size_t lane = 0; lane < active_lanes; ++lane) {
            if (gathered[lane] != expected) {
                std::cerr << "SVE2 TBL2 boundary result mismatch for index " << selected << " at lane " << lane
                          << " got=" << gathered[lane] << " expected=" << expected << '\n';
                return 3;
            }
        }
        if (gathered[lanes - 1U] != 0xfacefeedU) {
            std::cerr << "SVE2 TBL2 inactive lane was not preserved for index " << selected << '\n';
            return 3;
        }
    }

    // The production lookup uses 32-bit word indices. Even at VL=256 bytes,
    // its two source vectors contain only 128 words, so byte-index overflow is
    // avoided; UINT32_MAX above verifies that a wide out-of-range index is not
    // silently narrowed or wrapped into the table.

    alignas(64) std::uint16_t narrowed[128]{};
    alignas(64) std::uint16_t narrowed_bottom[128]{};
    alignas(64) std::uint8_t bytes[256]{};
    const svuint16_t bottom_half = svqxtnb_u32(narrowing_input);
    const svuint16_t both_halves = svqxtnt_u32(bottom_half, narrowing_input);
    svst1_u16(svptrue_b16(), narrowed_bottom, bottom_half);
    svst1_u16(svptrue_b16(), narrowed, both_halves);
    const svuint8_t bottom_bytes = svqxtnb_u16(both_halves);
    const svuint8_t all_bytes = svqxtnt_u16(bottom_bytes, both_halves);
    svst1_u8(svptrue_b8(), bytes, all_bytes);
    for (std::size_t lane = 0; lane < 2U * lanes; ++lane) {
        const std::uint16_t expected_bottom = lane % 2U == 0U ? static_cast<std::uint16_t>(indices[lane / 2U]) : 0U;
        const std::uint16_t expected_both = static_cast<std::uint16_t>(indices[lane / 2U]);
        if (narrowed_bottom[lane] != expected_bottom || narrowed[lane] != expected_both) {
            std::cerr << "SVE2 exact narrowing result mismatch at lane " << lane << " got=" << narrowed[lane]
                      << " bottom=" << narrowed_bottom[lane] << " expected-bottom=" << expected_bottom
                      << " expected-bottom-top=" << expected_both << " input=";
            for (std::size_t source_lane = 0; source_lane < lanes; ++source_lane)
                std::cerr << (source_lane == 0 ? "" : ",") << indices[source_lane];
            std::cerr << '\n';
            return 4;
        }
    }
    for (std::size_t lane = 0; lane < 4U * lanes; ++lane) {
        const std::uint8_t expected_all = static_cast<std::uint8_t>(indices[lane / 4U]);
        if (bytes[lane] != expected_all) {
            std::cerr << "SVE2 exact byte narrowing result mismatch at lane " << lane << '\n';
            return 5;
        }
    }

    alignas(64) std::uint32_t unsigned_narrow_input[64]{};
    alignas(64) std::int32_t signed_narrow_input[64]{};
    alignas(64) std::uint16_t unsigned_halfwords[128]{};
    alignas(64) std::int16_t signed_halfwords[128]{};
    alignas(64) std::uint16_t unsigned_narrow_bottom[128]{};
    alignas(64) std::uint16_t unsigned_narrow_all[128]{};
    alignas(64) std::int16_t signed_narrow_bottom[128]{};
    alignas(64) std::int16_t signed_narrow_all[128]{};
    alignas(64) std::uint32_t unsigned_widen_bottom[64]{};
    alignas(64) std::uint32_t unsigned_widen_top[64]{};
    alignas(64) std::int32_t signed_widen_bottom[64]{};
    alignas(64) std::int32_t signed_widen_top[64]{};
    constexpr std::array<std::uint32_t, 12> unsigned_patterns{
        0U, 1U, 0x7fffU, 0x8000U, 0xffffU, 0x10000U, 0x10001U, 0x7fffffffU,
        0x80000000U, 0xfffffffeU, 0xffffffffU, 0x12345678U};
    constexpr std::array<std::int32_t, 12> signed_patterns{
        std::numeric_limits<std::int32_t>::min(), -65537, -32769, -32768, -1, 0,
        1, 32767, 32768, 65535, 65536, std::numeric_limits<std::int32_t>::max()};
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        unsigned_narrow_input[lane] = unsigned_patterns[lane % unsigned_patterns.size()];
        signed_narrow_input[lane] = signed_patterns[lane % signed_patterns.size()];
    }
    for (std::size_t lane = 0; lane < 2U * lanes; ++lane) {
        unsigned_halfwords[lane] = static_cast<std::uint16_t>((lane * 977U + 0x81U) & 0xffffU);
        signed_halfwords[lane] = static_cast<std::int16_t>(static_cast<std::int32_t>((lane * 997U) % 60001U) - 30000);
    }

    const svuint32_t unsigned_narrow_vector = svld1_u32(pg32, unsigned_narrow_input);
    const svuint16_t unsigned_bottom = svqxtnb_u32(unsigned_narrow_vector);
    const svuint16_t unsigned_all = svqxtnt_u32(unsigned_bottom, unsigned_narrow_vector);
    svst1_u16(svptrue_b16(), unsigned_narrow_bottom, unsigned_bottom);
    svst1_u16(svptrue_b16(), unsigned_narrow_all, unsigned_all);
    const svint32_t signed_narrow_vector = svld1_s32(pg32, signed_narrow_input);
    const svint16_t signed_bottom = svqxtnb_s32(signed_narrow_vector);
    const svint16_t signed_all = svqxtnt_s32(signed_bottom, signed_narrow_vector);
    svst1_s16(svptrue_b16(), signed_narrow_bottom, signed_bottom);
    svst1_s16(svptrue_b16(), signed_narrow_all, signed_all);
    for (std::size_t lane = 0; lane < 2U * lanes; ++lane) {
        const std::uint32_t unsigned_source = unsigned_narrow_input[lane / 2U];
        const std::uint16_t expected_unsigned = unsigned_source > 0xffffU
                                                    ? 0xffffU
                                                    : static_cast<std::uint16_t>(unsigned_source);
        const std::int32_t signed_source = signed_narrow_input[lane / 2U];
        const std::int16_t expected_signed = signed_source < -32768
                                                 ? static_cast<std::int16_t>(-32768)
                                                 : signed_source > 32767
                                                       ? static_cast<std::int16_t>(32767)
                                                       : static_cast<std::int16_t>(signed_source);
        const std::uint16_t expected_unsigned_bottom = lane % 2U == 0U ? expected_unsigned : 0U;
        const std::int16_t expected_signed_bottom = lane % 2U == 0U ? expected_signed : 0;
        if (unsigned_narrow_bottom[lane] != expected_unsigned_bottom || unsigned_narrow_all[lane] != expected_unsigned ||
            signed_narrow_bottom[lane] != expected_signed_bottom || signed_narrow_all[lane] != expected_signed) {
            std::cerr << "SVE2 signed/unsigned saturation or bottom/top lane mismatch at lane " << lane << '\n';
            return 6;
        }
    }

    const svuint16_t unsigned_halfword_vector = svld1_u16(svptrue_b16(), unsigned_halfwords);
    const svuint32_t unsigned_widened_bottom = svshllb_n_u32(unsigned_halfword_vector, 0U);
    const svuint32_t unsigned_widened_top = svshllt_n_u32(unsigned_halfword_vector, 0U);
    svst1_u32(pg32, unsigned_widen_bottom, unsigned_widened_bottom);
    svst1_u32(pg32, unsigned_widen_top, unsigned_widened_top);
    const svint16_t signed_halfword_vector = svld1_s16(svptrue_b16(), signed_halfwords);
    const svint32_t signed_widened_bottom = svshllb_n_s32(signed_halfword_vector, 0U);
    const svint32_t signed_widened_top = svshllt_n_s32(signed_halfword_vector, 0U);
    svst1_s32(pg32, signed_widen_bottom, signed_widened_bottom);
    svst1_s32(pg32, signed_widen_top, signed_widened_top);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        if (unsigned_widen_bottom[lane] != unsigned_halfwords[2U * lane] ||
            unsigned_widen_top[lane] != unsigned_halfwords[2U * lane + 1U] ||
            signed_widen_bottom[lane] != signed_halfwords[2U * lane] ||
            signed_widen_top[lane] != signed_halfwords[2U * lane + 1U]) {
            std::cerr << "SVE2 signed/unsigned widening or even/odd lane mismatch at lane " << lane << '\n';
            return 7;
        }
    }

    alignas(64) std::uint8_t shifted_bottom_bytes[256]{};
    alignas(64) std::uint8_t shifted_all_bytes[256]{};
    alignas(64) std::uint8_t rounded_bottom_bytes[256]{};
    alignas(64) std::uint8_t rounded_all_bytes[256]{};
    const svuint8_t shifted_bottom = svshrnb_n_u16(unsigned_halfword_vector, 5U);
    const svuint8_t shifted_all = svshrnt_n_u16(shifted_bottom, unsigned_halfword_vector, 5U);
    const svuint8_t rounded_bottom = svrshrnb_n_u16(unsigned_halfword_vector, 5U);
    const svuint8_t rounded_all = svrshrnt_n_u16(rounded_bottom, unsigned_halfword_vector, 5U);
    svst1_u8(svptrue_b8(), shifted_bottom_bytes, shifted_bottom);
    svst1_u8(svptrue_b8(), shifted_all_bytes, shifted_all);
    svst1_u8(svptrue_b8(), rounded_bottom_bytes, rounded_bottom);
    svst1_u8(svptrue_b8(), rounded_all_bytes, rounded_all);
    for (std::size_t lane = 0; lane < 4U * lanes; ++lane) {
        const std::uint16_t source = unsigned_halfwords[lane / 2U];
        const std::uint8_t expected_truncated = static_cast<std::uint8_t>(source >> 5U);
        const std::uint8_t expected_rounded = static_cast<std::uint8_t>((source + 16U) >> 5U);
        const std::uint8_t expected_truncated_bottom = lane % 2U == 0U ? expected_truncated : 0U;
        const std::uint8_t expected_rounded_bottom = lane % 2U == 0U ? expected_rounded : 0U;
        if (shifted_bottom_bytes[lane] != expected_truncated_bottom || shifted_all_bytes[lane] != expected_truncated ||
            rounded_bottom_bytes[lane] != expected_rounded_bottom || rounded_all_bytes[lane] != expected_rounded) {
            std::cerr << "SVE2 non-rounding/rounding shift-narrow mismatch at lane " << lane << '\n';
            return 8;
        }
    }

    alignas(64) std::uint32_t insert_source[64]{};
    alignas(64) std::uint32_t insert_destination[64]{};
    alignas(64) std::uint32_t shifted_left[64]{};
    alignas(64) std::uint32_t shifted_right[64]{};
    alignas(64) std::uint32_t partial_store[64]{};
    constexpr std::uint32_t kInsertShift = 7U;
    constexpr std::uint32_t kInsertLowMask = (1U << kInsertShift) - 1U;
    constexpr std::uint32_t kInsertHighMask = ~((1U << (32U - kInsertShift)) - 1U);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        insert_source[lane] = 0x89abcdefU ^ static_cast<std::uint32_t>(lane * 0x1020304U);
        insert_destination[lane] = 0xa5a5005aU ^ static_cast<std::uint32_t>(lane * 0x01010101U);
        partial_store[lane] = 0xfacefeedU;
    }
    const svuint32_t insert_source_vector = svld1_u32(pg32, insert_source);
    const svuint32_t insert_destination_vector = svld1_u32(pg32, insert_destination);
    const svuint32_t sli_result = svsli_n_u32(insert_destination_vector, insert_source_vector, kInsertShift);
    const svuint32_t sri_result = svsri_n_u32(insert_destination_vector, insert_source_vector, kInsertShift);
    svst1_u32(pg32, shifted_left, sli_result);
    svst1_u32(pg32, shifted_right, sri_result);
    const std::size_t active_lanes = lanes - 1U;
    const svbool_t active32 = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(active_lanes));
    svst1_u32(active32, partial_store, sli_result);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        const std::uint32_t expected_left = (insert_destination[lane] & kInsertLowMask) |
                                            (insert_source[lane] << kInsertShift);
        const std::uint32_t expected_right = (insert_destination[lane] & kInsertHighMask) |
                                             (insert_source[lane] >> kInsertShift);
        if (shifted_left[lane] != expected_left || shifted_right[lane] != expected_right ||
            partial_store[lane] != (lane < active_lanes ? expected_left : 0xfacefeedU)) {
            std::cerr << "SVE2 shift-insert or predicated-tail result mismatch at lane " << lane << '\n';
            return 9;
        }
    }

    std::cout << "SVE2_PROBE=passed\n";
    std::cout << "SVE2_PROBE_HWCAP=" << hwcap << '\n';
    std::cout << "SVE2_PROBE_HWCAP2=" << hwcap2 << '\n';
    std::cout << "SVE2_PROBE_VL_BYTES=" << vector_bytes << '\n';
    std::cout << "SVE2_PROBE_TBL2=verified\n";
    std::cout << "SVE2_PROBE_UQXTNB_T=verified-within-range-inputs\n";
    std::cout << "SVE2_PROBE_SIGNED_UNSIGNED_NARROW_WIDEN=verified\n";
    std::cout << "SVE2_PROBE_SHRNB_ROUNDING_AND_LANE_ORDER=verified\n";
    std::cout << "SVE2_PROBE_SLI_SRI_AND_PARTIAL_STORE=verified\n";
    return 0;
#else
    std::cerr << "the SVE2 runtime probe requires Linux HWCAP reporting\n";
    return 2;
#endif
}
