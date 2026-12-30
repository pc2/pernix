#include <pernix/pernix.hpp>
#include <pernix/detail/integer_representation.hpp>
#include "../validation/oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <utility>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {
constexpr const auto& kBlockSizes = pernix::detail::supported_block_sizes;
constexpr u32 kBlockCount = 3;

constexpr std::array<u32, 5> kIndependentBlockSizeContract{64, 128, 256, 512, 1024};

consteval bool geometry_contract_is_correct() {
    using namespace pernix::detail;
    if (supported_block_size_count != kIndependentBlockSizeContract.size() ||
        supported_block_size_mask != 0b11111U || block_size_index(0) != supported_block_size_count ||
        block_size_index(96) != supported_block_size_count || block_size_from_index(supported_block_size_count) != 0) {
        return false;
    }

    for (usize index = 0; index < kIndependentBlockSizeContract.size(); ++index) {
        const u32 expected_bytes = kIndependentBlockSizeContract[index];
        if (supported_block_sizes[index] != expected_bytes || block_size_from_index(index) != expected_bytes ||
            !is_valid_block_size(expected_bytes) || block_size_index(expected_bytes) != index ||
            block_size_bit(expected_bytes) != static_cast<u16>(u16{1} << index)) {
            return false;
        }
        for (u8 bits = min_bit_width; bits <= max_bit_width; ++bits) {
            if (elements_per_block(bits, expected_bytes) != (expected_bytes * 8U) / bits ||
                bit_width_index(bits) != static_cast<usize>(bits - min_bit_width)) {
                return false;
            }
        }
    }

    return !is_valid_block_size(0) && !is_valid_block_size(32) && !is_valid_block_size(96) &&
           !is_valid_block_size(2048) && !is_valid_block_size(std::numeric_limits<usize>::max()) &&
           !is_valid_bit_width(0) && !is_valid_bit_width(33) &&
           bit_width_index(0) == supported_bit_width_count && bit_width_index(33) == supported_bit_width_count;
}

static_assert(geometry_contract_is_correct());

template <u8 Bits>
consteval bool integer_representation_is_correct() {
    constexpr u32 expected_mask = [] {
        if constexpr (Bits == 32) return std::numeric_limits<u32>::max();
        else return (u32{1} << Bits) - 1U;
    }();
    constexpr i64 expected_minimum = Bits == 1 ? 0 : -(i64{1} << (Bits - 1U));
    constexpr i64 expected_maximum = Bits == 1 ? 1 : (i64{1} << (Bits - 1U)) - 1;
    constexpr u32 sign_bit = u32{1} << (Bits - 1U);
    const i32 expected_sign_extension = Bits == 1 ? 1 : static_cast<i32>(expected_minimum);
    return pernix::detail::bit_mask<Bits>() == expected_mask &&
           pernix::detail::codec_contract::raw_mask(Bits) == expected_mask &&
           pernix::detail::codec_contract::raw_mask_unchecked(Bits) == expected_mask &&
           pernix::detail::codec_contract::signed_minimum(Bits) == expected_minimum &&
           pernix::detail::codec_contract::signed_maximum(Bits) == expected_maximum &&
           pernix::detail::sign_extend<Bits>(expected_mask) == (Bits == 1 ? 1 : -1) &&
           pernix::detail::codec_contract::sign_extend_unchecked(expected_mask, Bits) == (Bits == 1 ? 1 : -1) &&
           pernix::detail::sign_extend<Bits>(sign_bit) == expected_sign_extension;
}

template <std::size_t... Indices>
consteval bool all_integer_representations_are_correct(std::index_sequence<Indices...>) {
    return (integer_representation_is_correct<static_cast<u8>(Indices + 1U)>() && ...);
}

static_assert(all_integer_representations_are_correct(std::make_index_sequence<pernix::detail::supported_bit_width_count>{}));
static_assert(std::is_signed_v<pernix::detail::SignedQuantizedValue>);
static_assert(std::is_unsigned_v<pernix::detail::RawPackedValue>);
static_assert(pernix::detail::codec_contract::raw_mask(0) == 0);
static_assert(pernix::detail::codec_contract::raw_mask(33) == std::numeric_limits<u32>::max());
static_assert(pernix::detail::codec_contract::raw_mask_unchecked(1) == 1U);
static_assert(pernix::detail::codec_contract::raw_mask_unchecked(32) == std::numeric_limits<u32>::max());
static_assert(pernix::detail::codec_contract::signed_minimum(0) == 0);
static_assert(pernix::detail::codec_contract::signed_minimum(33) == 0);
static_assert(pernix::detail::codec_contract::signed_maximum(0) == 0);
static_assert(pernix::detail::codec_contract::signed_maximum(33) == 0);
static_assert(pernix::detail::codec_contract::sign_extend(1, 0) == 0);
static_assert(pernix::detail::codec_contract::sign_extend(1, 33) == 0);
static_assert(pernix::detail::codec_contract::sign_extend(0xffffffffU, 32) == -1);

struct CodecCase {
    u8 bit_width;
    u32 block_size;
    bool use_double;
};

std::vector<CodecCase> make_codec_cases() {
    std::vector<CodecCase> cases;
    cases.reserve(32 * kBlockSizes.size() * 2);
    for (u8 bit_width = pernix::min_bit_width(); bit_width <= pernix::max_bit_width(); ++bit_width) {
        for (const u32 block_size : kBlockSizes) {
            cases.push_back({bit_width, block_size, false});
            cases.push_back({bit_width, block_size, true});
        }
    }
    return cases;
}

const std::vector<CodecCase> kCodecCases = make_codec_cases();

std::string codec_case_name(const testing::TestParamInfo<CodecCase>& info) {
    std::ostringstream name;
    name << "BitWidth_" << static_cast<u32>(info.param.bit_width) << "_BlockSize_" << info.param.block_size << '_'
         << (info.param.use_double ? "F64" : "F32");
    return name.str();
}

u32 test_seed() {
    constexpr u32 default_seed = 0x5eed1234U;
    const char* seed_text      = std::getenv("PERNIX_TEST_SEED");
    if (seed_text == nullptr || *seed_text == '\0') {
        return default_seed;
    }

    char* end                  = nullptr;
    const unsigned long parsed = std::strtoul(seed_text, &end, 0);
    if (end == seed_text || *end != '\0' || parsed > std::numeric_limits<u32>::max()) {
        return default_seed;
    }
    return static_cast<u32>(parsed);
}

i32 minimum_code(const u8 bit_width) {
    return static_cast<i32>(pernix::validation::signed_minimum(bit_width));
}

i32 maximum_code(const u8 bit_width) {
    return static_cast<i32>(pernix::validation::signed_maximum(bit_width));
}

std::vector<i32> make_codes(const CodecCase& test_case, const u32 seed) {
    const u32 elements_per_block = (test_case.block_size * 8U) / test_case.bit_width;
    const u32 elements           = elements_per_block * kBlockCount;
    const i32 minimum            = minimum_code(test_case.bit_width);
    const i32 maximum            = maximum_code(test_case.bit_width);
    std::mt19937 generator(seed);
    const u32 mask = pernix::validation::raw_value_mask(test_case.bit_width);

    std::vector<i32> codes(elements);
    for (u32 index = 0; index < elements; ++index) {
        switch (index % 8U) {
            case 0:
                codes[index] = minimum;
                break;
            case 1:
                codes[index] = maximum;
                break;
            case 2:
                codes[index] = 0;
                break;
            case 3:
                codes[index] = test_case.bit_width == 1 ? 1 : -1;
                break;
            default:
                codes[index] = pernix::validation::interpret_signed(generator() & mask, test_case.bit_width);
                break;
        }
    }
    return codes;
}

std::string backend_name(const pernix::Backend backend) {
    switch (backend) {
        case pernix::Backend::X86Avx2:
            return "X86Avx2";
        case pernix::Backend::X86Bmi2:
            return "X86Bmi2";
        case pernix::Backend::X86Avx512Vbmi:
            return "X86Avx512Vbmi";
        case pernix::Backend::Arm64Neon:
            return "Arm64Neon";
        case pernix::Backend::Arm64Sve:
            return "Arm64Sve";
        default:
            return "Fallback";
    }
}

pernix::Backend backend_from_name(const std::string_view name) {
    if (name == "X86Avx2") {
        return pernix::Backend::X86Avx2;
    }
    if (name == "X86Bmi2") {
        return pernix::Backend::X86Bmi2;
    }
    if (name == "X86Avx512Vbmi") {
        return pernix::Backend::X86Avx512Vbmi;
    }
    if (name == "Arm64Neon") {
        return pernix::Backend::Arm64Neon;
    }
    if (name == "Arm64Sve") {
        return pernix::Backend::Arm64Sve;
    }
    return pernix::Backend::Auto;
}

template <typename FloatT>
void check_backend_matrix(const CodecCase& test_case, const u32 seed, const std::vector<i32>& source_codes,
                          const std::vector<u8>& reference_bytes) {
    constexpr std::array<pernix::Backend, 5> backends{
        pernix::Backend::X86Avx2,   pernix::Backend::X86Bmi2,  pernix::Backend::X86Avx512Vbmi,
        pernix::Backend::Arm64Neon, pernix::Backend::Arm64Sve,
    };

    std::vector<FloatT> input(source_codes.size());
    std::transform(source_codes.begin(), source_codes.end(), input.begin(), [](const i32 value) { return static_cast<FloatT>(value); });
    std::vector<FloatT> expected_signed(source_codes.size());
    std::vector<FloatT> expected_unsigned(source_codes.size());
    ASSERT_TRUE(pernix::validation::dequantize_oracle(std::span<const u8>(reference_bytes), test_case.bit_width,
                                                       test_case.block_size, kBlockCount, FloatT{1}, true,
                                                       std::span<FloatT>(expected_signed)));
    ASSERT_TRUE(pernix::validation::dequantize_oracle(std::span<const u8>(reference_bytes), test_case.bit_width,
                                                       test_case.block_size, kBlockCount, FloatT{1}, false,
                                                       std::span<FloatT>(expected_unsigned)));

    for (const pernix::Backend backend : backends) {
        pernix::Dispatcher dispatcher;
        const pernix::Status create_status = pernix::Dispatcher::create(backend, dispatcher);
        if (create_status == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) {
            continue;
        }
        ASSERT_EQ(create_status, PERNIX_STATUS_OK) << "backend=" << backend_name(backend);

        SCOPED_TRACE("backend=" + backend_name(backend));
        std::vector<FloatT> restored(source_codes.size());
        const pernix::Status decompress_status = dispatcher.decompress_blocks(
            test_case.bit_width, test_case.block_size, std::span<const u8>(reference_bytes), FloatT{1}, std::span<FloatT>(restored),
            kBlockCount, true);
        if (decompress_status == PERNIX_STATUS_OK) {
            EXPECT_EQ(restored, expected_signed) << "seed=" << seed;
        } else {
            EXPECT_EQ(decompress_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) << "backend=" << backend_name(backend);
        }

        std::vector<FloatT> unsigned_restored(source_codes.size());
        const pernix::Status unsigned_status = dispatcher.decompress_blocks(
            test_case.bit_width, test_case.block_size, std::span<const u8>(reference_bytes), FloatT{1},
            std::span<FloatT>(unsigned_restored), kBlockCount, false);
        if (unsigned_status == PERNIX_STATUS_OK) {
            EXPECT_EQ(unsigned_restored, expected_unsigned) << "seed=" << seed;
        } else {
            EXPECT_EQ(unsigned_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) << "backend=" << backend_name(backend);
        }

        const u32 elements_per_block = (test_case.block_size * 8U) / test_case.bit_width;
        std::vector<FloatT> single_restored(elements_per_block);
        const pernix::Status single_decompress_status = dispatcher.decompress_block(
            test_case.bit_width, test_case.block_size, std::span<const u8>(reference_bytes).first(test_case.block_size), FloatT{1},
            std::span<FloatT>(single_restored), true);
        if (single_decompress_status == PERNIX_STATUS_OK) {
            EXPECT_TRUE(std::equal(single_restored.begin(), single_restored.end(), expected_signed.begin())) << "seed=" << seed;
        } else {
            EXPECT_EQ(single_decompress_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) << "backend=" << backend_name(backend);
        }

        std::vector<u8> compressed(reference_bytes.size());
        const pernix::Status compress_status = dispatcher.compress_blocks(
            test_case.bit_width, test_case.block_size, std::span<const FloatT>(input), FloatT{1}, std::span<u8>(compressed), kBlockCount);
        std::vector<u8> single_compressed(test_case.block_size);
        const pernix::Status single_compress_status =
            dispatcher.compress_block(test_case.bit_width, test_case.block_size, std::span<const FloatT>(input).first(elements_per_block),
                                      FloatT{1}, std::span<u8>(single_compressed));
        if (compress_status == PERNIX_STATUS_OK) {
            ASSERT_EQ(single_compress_status, PERNIX_STATUS_OK)
                << "bit_width=" << static_cast<u32>(test_case.bit_width) << ", block_size=" << test_case.block_size;
            EXPECT_EQ(compressed, reference_bytes);
            EXPECT_TRUE(std::equal(single_compressed.begin(), single_compressed.end(), reference_bytes.begin()));
        } else {
            EXPECT_EQ(compress_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION)
                << "bit_width=" << static_cast<u32>(test_case.bit_width) << ", block_size=" << test_case.block_size;
            EXPECT_EQ(single_compress_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION)
                << "bit_width=" << static_cast<u32>(test_case.bit_width) << ", block_size=" << test_case.block_size;
        }
    }
}

template <typename FloatT>
void check_codec_case(const CodecCase& test_case) {
    const u32 seed =
        test_seed() ^ (static_cast<u32>(test_case.bit_width) << 24U) ^ test_case.block_size ^ (test_case.use_double ? 0xd0b1eU : 0xf032U);
    std::ostringstream context;
    context << "bit_width=" << static_cast<u32>(test_case.bit_width) << ", block_size=" << test_case.block_size << ", float_type=f"
            << (test_case.use_double ? 64 : 32) << ", seed=" << seed;
    SCOPED_TRACE(context.str());

    const std::vector<i32> source_codes = make_codes(test_case, seed);
    std::vector<FloatT> input(source_codes.size());
    std::transform(source_codes.begin(), source_codes.end(), input.begin(), [](const i32 value) { return static_cast<FloatT>(value); });
    std::vector<u8> expected_bytes(static_cast<usize>(test_case.block_size) * kBlockCount);
    ASSERT_TRUE(pernix::validation::compress_oracle(std::span<const FloatT>(input), test_case.bit_width, test_case.block_size,
                                                    FloatT{1}, std::span<u8>(expected_bytes)));

    pernix::Dispatcher fallback;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, fallback), PERNIX_STATUS_OK);

    std::vector<u8> compressed(expected_bytes.size(), 0);
    ASSERT_EQ(fallback.compress_blocks(test_case.bit_width, test_case.block_size, std::span<const FloatT>(input), FloatT{1},
                                       std::span<u8>(compressed), kBlockCount),
              PERNIX_STATUS_OK);
    EXPECT_EQ(compressed, expected_bytes);

    std::vector<FloatT> expected_signed(source_codes.size());
    std::vector<FloatT> expected_unsigned(source_codes.size());
    ASSERT_TRUE(pernix::validation::dequantize_oracle(std::span<const u8>(expected_bytes), test_case.bit_width,
                                                       test_case.block_size, kBlockCount, FloatT{1}, true,
                                                       std::span<FloatT>(expected_signed)));
    ASSERT_TRUE(pernix::validation::dequantize_oracle(std::span<const u8>(expected_bytes), test_case.bit_width,
                                                       test_case.block_size, kBlockCount, FloatT{1}, false,
                                                       std::span<FloatT>(expected_unsigned)));

    std::vector<FloatT> restored(source_codes.size());
    ASSERT_EQ(fallback.decompress_blocks(test_case.bit_width, test_case.block_size, std::span<const u8>(expected_bytes), FloatT{1},
                                         std::span<FloatT>(restored), kBlockCount, true),
              PERNIX_STATUS_OK);
    EXPECT_EQ(restored, expected_signed);

    std::vector<FloatT> unsigned_restored(source_codes.size());
    ASSERT_EQ(fallback.decompress_blocks(test_case.bit_width, test_case.block_size, std::span<const u8>(expected_bytes), FloatT{1},
                                         std::span<FloatT>(unsigned_restored), kBlockCount, false),
              PERNIX_STATUS_OK);
    EXPECT_EQ(unsigned_restored, expected_unsigned);

    const u32 elements_per_block = (test_case.block_size * 8U) / test_case.bit_width;
    std::vector<u8> single_block(test_case.block_size);
    ASSERT_EQ(fallback.compress_block(test_case.bit_width, test_case.block_size, std::span<const FloatT>(input).first(elements_per_block),
                                      FloatT{1}, std::span<u8>(single_block)),
              PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(single_block.begin(), single_block.end(), expected_bytes.begin()));

    std::vector<FloatT> single_restored(elements_per_block);
    ASSERT_EQ(fallback.decompress_block(test_case.bit_width, test_case.block_size, std::span<const u8>(single_block), FloatT{1},
                                        std::span<FloatT>(single_restored), true),
              PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(single_restored.begin(), single_restored.end(), expected_signed.begin()));

    const FloatT minimum = static_cast<FloatT>(minimum_code(test_case.bit_width));
    const FloatT maximum = static_cast<FloatT>(maximum_code(test_case.bit_width));
    const std::array<FloatT, 10> boundary_values{
        minimum - FloatT{1},      minimum - FloatT{0.5},    minimum + FloatT{0.5}, static_cast<FloatT>(-1.5), static_cast<FloatT>(-0.5),
        static_cast<FloatT>(0.5), static_cast<FloatT>(1.5), maximum - FloatT{0.5}, maximum + FloatT{0.5},     maximum + FloatT{1},
    };
    std::vector<FloatT> boundary_input(elements_per_block);
    for (u32 index = 0; index < elements_per_block; ++index) {
        const FloatT value    = boundary_values[index % boundary_values.size()];
        boundary_input[index] = value;
    }
    std::vector<u8> boundary_reference(test_case.block_size);
    ASSERT_TRUE(pernix::validation::compress_oracle(std::span<const FloatT>(boundary_input), test_case.bit_width,
                                                    test_case.block_size, FloatT{1}, std::span<u8>(boundary_reference)));
    std::vector<u8> boundary_compressed(test_case.block_size);
    ASSERT_EQ(fallback.compress_block(test_case.bit_width, test_case.block_size, std::span<const FloatT>(boundary_input), FloatT{1},
                                      std::span<u8>(boundary_compressed)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(boundary_compressed, boundary_reference) << "quantization boundary rounding/clamping";

    check_backend_matrix<FloatT>(test_case, seed, source_codes, expected_bytes);
}

class CodecMatrixTest : public testing::TestWithParam<CodecCase> {};

void check_golden_vector(const u8 bit_width, const std::vector<i32>& prefix, const std::vector<u8>& expected_prefix) {
    constexpr u32 block_size = 64;
    const u32 elements       = (block_size * 8U) / bit_width;
    ASSERT_LE(prefix.size(), elements);

    std::vector<float> input(elements, 0.0f);
    std::transform(prefix.begin(), prefix.end(), input.begin(), [](const i32 value) { return static_cast<float>(value); });
    std::vector<u8> compressed(block_size, 0);
    std::vector<u8> expected(block_size, 0);
    std::copy(expected_prefix.begin(), expected_prefix.end(), expected.begin());

    pernix::Dispatcher fallback;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, fallback), PERNIX_STATUS_OK);
    ASSERT_EQ(fallback.compress_block(bit_width, block_size, std::span<const float>(input), 1.0f, std::span<u8>(compressed)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(compressed, expected);
}

TEST_P(CodecMatrixTest, MatchesIndependentBitModelAcrossAllBackends) {
    const CodecCase test_case = GetParam();
    if (test_case.use_double) {
        check_codec_case<double>(test_case);
    } else {
        check_codec_case<float>(test_case);
    }
}

INSTANTIATE_TEST_SUITE_P(AllWidthsAndBlockSizes, CodecMatrixTest, testing::ValuesIn(kCodecCases), codec_case_name);

TEST(CodecGoldenVectorTest, PacksKnownValuesLeastSignificantBitsFirst) {
    check_golden_vector(1, {0, 1, 1, 0, 1, 0, 0, 1}, {0x96});
    check_golden_vector(3, {1, -1, 2, -2, 3, -3, 0, 0}, {0xb9, 0xbc, 0x02});
    check_golden_vector(4, {1, -2, 7, -8}, {0xe1, 0x87});
    check_golden_vector(24, {0x123456, -1}, {0x56, 0x34, 0x12, 0xff, 0xff, 0xff});
}

TEST(DispatcherContractTest, AutoUsesCanonicalImplementationAndDoesNotPromoteLegacyCodecs) {
    pernix::Dispatcher automatic;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Auto, automatic), PERNIX_STATUS_OK);
    EXPECT_EQ(automatic.backend(), pernix::Backend::Fallback);

    pernix::Dispatcher explicit_legacy;
    const auto legacy_status = pernix::Dispatcher::create(pernix::Backend::X86Avx2, explicit_legacy);
    if (legacy_status == PERNIX_STATUS_OK) {
        EXPECT_EQ(explicit_legacy.backend(), pernix::Backend::X86Avx2);
    } else {
        EXPECT_EQ(legacy_status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    }
}

TEST(DispatcherContractTest, RejectsInvalidBackendAndPreservesMoveOwnership) {
    pernix::Dispatcher output;
    EXPECT_EQ(pernix::Dispatcher::create(static_cast<pernix::Backend>(7), output), PERNIX_STATUS_UNSUPPORTED_BACKEND);
    EXPECT_EQ(pernix::Dispatcher::create(static_cast<pernix::Backend>(8), output), PERNIX_STATUS_UNSUPPORTED_BACKEND);
    EXPECT_EQ(pernix::Dispatcher::create(static_cast<pernix::Backend>(255), output), PERNIX_STATUS_UNSUPPORTED_BACKEND);
    EXPECT_FALSE(output.configured());
    std::array<float, 32> input{};
    std::array<u8, 64> compressed{};
    EXPECT_EQ(output.compress_block(16, 64, std::span<const float>(input), 1.0f, std::span<u8>(compressed)),
              PERNIX_STATUS_INVALID_ARGUMENT);

    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, output), PERNIX_STATUS_OK);
    pernix::Dispatcher moved(std::move(output));
    EXPECT_TRUE(moved.configured());
    EXPECT_FALSE(output.configured());
}

TEST(DispatcherCapabilityTest, RejectsUnsafeAvx2StoresAndAutoFallsBackForWidthsAboveSimdLimits) {
    pernix::Dispatcher avx2;
    if (pernix::Dispatcher::create(pernix::Backend::X86Avx2, avx2) != PERNIX_STATUS_OK) {
        GTEST_SKIP() << "AVX2 is not available on this host";
    }

    constexpr std::array<std::pair<u8, u32>, 18> unsafe_avx2_configs{
        std::pair<u8, u32>{1, 64},   {2, 64},    {9, 64},    {21, 64},  {1, 128},  {2, 128},  {9, 128},  {21, 128}, {1, 256},
        {2, 256},                  {5, 256},    {17, 256},  {1, 512},  {2, 512},  {5, 512},  {17, 512}, {1, 1024}, {2, 1024},
    };
    for (const auto [bits, block_bytes] : unsafe_avx2_configs) {
        const usize values = pernix::detail::elements_per_block(bits, block_bytes);
        std::vector<float> input(values, 0.5F);
        std::vector<u8> output(block_bytes, 0xa5U);
        EXPECT_EQ(avx2.compress_block(bits, block_bytes, std::span<const float>(input), 1.0F, std::span<u8>(output)),
                  PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION)
            << "bits=" << static_cast<unsigned>(bits) << ", block=" << block_bytes;
    }

    pernix::Dispatcher automatic;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Auto, automatic), PERNIX_STATUS_OK);
    for (const u8 bits : {u8{25}, u8{26}, u8{27}, u8{28}, u8{29}, u8{30}, u8{31}, u8{32}}) {
        const usize values = pernix::detail::elements_per_block(bits, 64);
        std::vector<double> input(values, 0.5);
        std::vector<u8> packed(64);
        EXPECT_EQ(automatic.compress_block(bits, 64, std::span<const double>(input), 1.0, std::span<u8>(packed)), PERNIX_STATUS_OK)
            << "bits=" << static_cast<unsigned>(bits);
    }
}

TEST(DispatcherCapabilityTest, Bmi2CompleteCodecRequiresAvx2AndBmi2) {
#if defined(PERNIX_BUILD_X86_BMI2)
    using namespace pernix::internal;
    using namespace pernix::internal::dispatch_registry;
    CpuFeatures bmi2_only{};
    bmi2_only.bmi2 = true;

    pernix::Backend resolved = pernix::Backend::Auto;
    EXPECT_EQ(resolve_codec_backend_for(pernix::Backend::X86Bmi2, true, 12, 64, bmi2_only, &resolved, true),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_EQ(resolved, pernix::Backend::Auto);

    CpuFeatures avx2_bmi2{};
    avx2_bmi2.avx2 = true;
    avx2_bmi2.bmi2 = true;
    EXPECT_EQ(resolve_codec_backend_for(pernix::Backend::X86Bmi2, true, 12, 64, avx2_bmi2, &resolved, true),
              PERNIX_STATUS_OK);
    EXPECT_EQ(resolved, pernix::Backend::X86Bmi2);

    resolved = pernix::Backend::Auto;
    EXPECT_EQ(resolve_codec_backend_for(pernix::Backend::Auto, true, 12, 64, bmi2_only, &resolved, true),
              PERNIX_STATUS_OK);
    EXPECT_EQ(resolved, pernix::Backend::Fallback);
#else
    GTEST_SKIP() << "AVX2/BMI2 legacy complete codec is not compiled";
#endif
}

TEST(BackendAvailabilityTest, RequiredBackendsAreAvailableWhenConfiguredByCtest) {
    const char* required_text = std::getenv("PERNIX_TEST_REQUIRED_BACKENDS");
    if (required_text == nullptr || *required_text == '\0') {
        SUCCEED();
        return;
    }

    std::istringstream names(required_text);
    std::string name;
    while (std::getline(names, name, ',')) {
        const pernix::Backend backend = backend_from_name(name);
        ASSERT_NE(backend, pernix::Backend::Auto) << "unknown required backend: " << name;
        pernix::Dispatcher dispatcher;
        ASSERT_EQ(pernix::Dispatcher::create(backend, dispatcher), PERNIX_STATUS_OK) << "required backend=" << name;
    }
}
}  // namespace
