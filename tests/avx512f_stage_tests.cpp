#include <pernix/detail/cpu_features.hpp>
#include <pernix/detail/implementation_registry.hpp>
#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include <gtest/gtest.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;
using pernix::internal::dispatch_registry::StageBackend;
using pernix::internal::dispatch_registry::StageDequantization;
using pernix::internal::dispatch_registry::StagePacking;
using pernix::internal::dispatch_registry::StageQuantization;
using pernix::internal::dispatch_registry::StageUnpacking;

constexpr std::array<int, 4> kRoundingModes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};

struct RoundingModeGuard {
    int original = std::fegetround();
    ~RoundingModeGuard() {
        if (original != -1) static_cast<void>(std::fesetround(original));
    }
};

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
struct MxcsrGuard {
    unsigned original = _mm_getcsr();
    ~MxcsrGuard() { _mm_setcsr(original); }
};
#endif

template <unsigned Bits, typename FloatT>
void verify_quantize_rounding() {
    const std::int64_t minimum = Bits == 1 ? 0 : -(std::int64_t{1} << (Bits - 1U));
    const std::int64_t maximum = Bits == 1 ? 1 : (std::int64_t{1} << (Bits - 1U)) - 1;
    std::vector<FloatT> pattern{FloatT{0}, -FloatT{0}, FloatT{0.5}, FloatT{-0.5}, FloatT{1.5}, FloatT{-1.5},
                                std::nextafter(FloatT{0.5}, FloatT{0}), std::nextafter(FloatT{0.5}, FloatT{1}),
                                std::nextafter(FloatT{-0.5}, FloatT{-1}), std::nextafter(FloatT{-0.5}, FloatT{0}),
                                static_cast<FloatT>(minimum) - FloatT{1}, static_cast<FloatT>(minimum),
                                std::nextafter(static_cast<FloatT>(minimum), -std::numeric_limits<FloatT>::infinity()),
                                std::nextafter(static_cast<FloatT>(minimum), std::numeric_limits<FloatT>::infinity()),
                                std::nextafter(static_cast<FloatT>(maximum), -std::numeric_limits<FloatT>::infinity()),
                                static_cast<FloatT>(maximum),
                                std::nextafter(static_cast<FloatT>(maximum), std::numeric_limits<FloatT>::infinity()),
                                std::numeric_limits<FloatT>::infinity(), -std::numeric_limits<FloatT>::infinity(),
                                std::numeric_limits<FloatT>::quiet_NaN(), std::numeric_limits<FloatT>::denorm_min(),
                                -std::numeric_limits<FloatT>::denorm_min(), std::numeric_limits<FloatT>::max()};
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
    std::span<FloatT> mutable_input(input_storage.data() + 1U, pattern.size());
    std::copy(pattern.begin(), pattern.end(), mutable_input.begin());
    const std::span<const FloatT> input = mutable_input;
    constexpr SignedQuantizedValue kCanary = 0x5a5a5a5a;
    std::vector<SignedQuantizedValue> scalar_storage(input.size() + 2U, kCanary);
    std::vector<SignedQuantizedValue> avx512_storage(input.size() + 2U, kCanary);
    const auto scalar_output = std::span<SignedQuantizedValue>(scalar_storage.data() + 1U, input.size());
    const auto avx512_output = std::span<SignedQuantizedValue>(avx512_storage.data() + 1U, input.size());

    const RoundingModeGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>::quantize(input, FloatT{1}, scalar_output)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX512F, Bits, FloatT>::quantize(input, FloatT{1}, avx512_output)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar_output.begin(), scalar_output.end(), avx512_output.begin()))
            << "Bits=" << Bits << " mode=" << mode << " FloatT=" << typeid(FloatT).name();
    }
    EXPECT_EQ(scalar_storage.front(), kCanary);
    EXPECT_EQ(scalar_storage.back(), kCanary);
    EXPECT_EQ(avx512_storage.front(), kCanary);
    EXPECT_EQ(avx512_storage.back(), kCanary);
}

template <typename FloatT, std::size_t... Indices>
void verify_quantize_matrix(std::index_sequence<Indices...>) {
    (verify_quantize_rounding<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}

template <unsigned Bits, typename FloatT>
void verify_dequantize_values() {
    const std::array<SignedQuantizedValue, 12> signed_values{
        std::numeric_limits<SignedQuantizedValue>::min(), -16777217, -65537, -1, 0, 1,
        65535, 65536, 16777217, 2147483000, 2147483646, std::numeric_limits<SignedQuantizedValue>::max()};
    const std::array<RawPackedValue, 12> raw_values{
        0U, 1U, 255U, 65535U, 65536U, 16777217U, 0x7fffffffU, 0x80000000U,
        0xffffff00U, 0xfffffffeU, 0xffffffffU, 0x9e3779b9U};
    const FloatT scale = FloatT{0.125};
    std::array<FloatT, signed_values.size()> scalar_signed{};
    std::array<FloatT, signed_values.size()> avx512_signed{};
    std::array<FloatT, raw_values.size()> scalar_raw{};
    std::array<FloatT, raw_values.size()> avx512_raw{};
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, Bits, FloatT>::template dequantize<SignedQuantizedValue>(
                  signed_values, scale, scalar_signed)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, Bits, FloatT>::template dequantize<SignedQuantizedValue>(
                  signed_values, scale, avx512_signed)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, Bits, FloatT>::template dequantize<RawPackedValue>(
                  raw_values, scale, scalar_raw)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, Bits, FloatT>::template dequantize<RawPackedValue>(
                  raw_values, scale, avx512_raw)), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_signed, avx512_signed) << "Bits=" << Bits << " FloatT=" << typeid(FloatT).name();
    EXPECT_EQ(scalar_raw, avx512_raw) << "Bits=" << Bits << " FloatT=" << typeid(FloatT).name();
}

template <typename FloatT, std::size_t... Indices>
void verify_dequantize_matrix(std::index_sequence<Indices...>) {
    (verify_dequantize_values<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT, typename PackBackendTag = pernix::backend::Scalar,
          typename UnpackBackendTag = pernix::backend::Scalar>
void verify_mixed_pipeline() {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using Compressor = pernix::StagedCompressor<pernix::backend::AVX512F, PackBackendTag,
                                                pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                Bits, BlockBytes, FloatT>;
    using Decompressor = pernix::StagedDecompressor<UnpackBackendTag, pernix::backend::AVX512F,
                                                    pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                    Bits, BlockBytes, FloatT>;
    std::vector<FloatT> input(Layout::values);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<FloatT>(static_cast<int>(index % 37U) - 18) / FloatT{3};
    const FloatT inverse_scale = static_cast<FloatT>((Bits == 1U) ? 1 : (std::int64_t{1} << (Bits - 1U)) - 1);
    const FloatT scale = FloatT{1} / inverse_scale;
    std::vector<u8> scalar_packed(BlockBytes);
    std::vector<u8> avx512_packed(BlockBytes);
    std::vector<FloatT> scalar_decoded(Layout::values);
    std::vector<FloatT> avx512_decoded(Layout::values);
    ASSERT_EQ((pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::Scalar,
                                       pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                       Bits, BlockBytes, FloatT>::compress(input, inverse_scale, scalar_packed)), PERNIX_STATUS_OK);
    ASSERT_EQ(Compressor::compress(input, inverse_scale, avx512_packed), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_packed, avx512_packed) << "Bits=" << Bits << " BlockBytes=" << BlockBytes;
    ASSERT_EQ((pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::Scalar,
                                          pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                          Bits, BlockBytes, FloatT>::decompress(scalar_packed, scale, scalar_decoded, true)),
              PERNIX_STATUS_OK);
    ASSERT_EQ(Decompressor::decompress(avx512_packed, scale, avx512_decoded, true), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_decoded, avx512_decoded) << "Bits=" << Bits << " BlockBytes=" << BlockBytes;
}

template <std::size_t BlockBytes, typename FloatT>
void verify_pipeline_width_set() {
    verify_mixed_pipeline<1, BlockBytes, FloatT>();
    verify_mixed_pipeline<12, BlockBytes, FloatT>();
    verify_mixed_pipeline<25, BlockBytes, FloatT>();
    verify_mixed_pipeline<32, BlockBytes, FloatT>();
}

#if defined(__linux__)
class GuardedTailPage {
public:
    explicit GuardedTailPage(const std::size_t required_bytes) {
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (page_size <= 0) return;
        guard_bytes_ = static_cast<std::size_t>(page_size);
        page_bytes_ = ((required_bytes + guard_bytes_ - 1U) / guard_bytes_) * guard_bytes_;
        mapping_bytes_ = page_bytes_ + guard_bytes_;
        region_ = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region_ == MAP_FAILED) return;
        auto* const guard = static_cast<std::byte*>(region_) + page_bytes_;
        if (::mprotect(guard, guard_bytes_, PROT_NONE) != 0) {
            ::munmap(region_, mapping_bytes_);
            region_ = MAP_FAILED;
        }
    }
    GuardedTailPage(const GuardedTailPage&) = delete;
    GuardedTailPage& operator=(const GuardedTailPage&) = delete;
    ~GuardedTailPage() {
        if (region_ != MAP_FAILED) ::munmap(region_, mapping_bytes_);
    }
    bool valid() const noexcept { return region_ != MAP_FAILED; }
    template <typename T>
    std::span<T> ending_at_guard(const std::size_t count) const noexcept {
        auto* const data = static_cast<std::byte*>(region_) + page_bytes_ - count * sizeof(T);
        return {reinterpret_cast<T*>(data), count};
    }
private:
    void* region_{MAP_FAILED};
    std::size_t guard_bytes_{};
    std::size_t page_bytes_{};
    std::size_t mapping_bytes_{};
};

template <typename FloatT, std::size_t Lanes>
void verify_guarded_numeric_tail() {
    GuardedTailPage input_page(Lanes * sizeof(FloatT));
    GuardedTailPage quantized_page(Lanes * sizeof(SignedQuantizedValue));
    GuardedTailPage signed_page(Lanes * sizeof(SignedQuantizedValue));
    GuardedTailPage raw_page(Lanes * sizeof(RawPackedValue));
    GuardedTailPage output_page(Lanes * sizeof(FloatT));
    ASSERT_TRUE(input_page.valid());
    ASSERT_TRUE(quantized_page.valid());
    ASSERT_TRUE(signed_page.valid());
    ASSERT_TRUE(raw_page.valid());
    ASSERT_TRUE(output_page.valid());
    for (std::size_t count = 1; count <= Lanes; ++count) {
        auto input = input_page.template ending_at_guard<FloatT>(count);
        auto quantized = quantized_page.template ending_at_guard<SignedQuantizedValue>(count);
        auto signed_input = signed_page.template ending_at_guard<SignedQuantizedValue>(count);
        auto raw_input = raw_page.template ending_at_guard<RawPackedValue>(count);
        auto output = output_page.template ending_at_guard<FloatT>(count);
        std::array<SignedQuantizedValue, Lanes> scalar_quantized{};
        std::array<FloatT, Lanes> scalar_dequantized{};
        for (std::size_t index = 0; index < count; ++index) {
            input[index] = static_cast<FloatT>(static_cast<int>(index) - 5) / FloatT{2};
            signed_input[index] = static_cast<SignedQuantizedValue>(static_cast<int>(index) - 5);
            raw_input[index] = static_cast<RawPackedValue>(0xfffffff0U + static_cast<unsigned>(index));
        }
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 32, FloatT>::quantize(input, FloatT{7}, scalar_quantized)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 32, FloatT>::quantize(input, FloatT{7}, quantized)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(quantized.begin(), quantized.end(), scalar_quantized.begin()));
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 32, FloatT>::template dequantize<RawPackedValue>(
                      raw_input, FloatT{0.25}, output)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, FloatT>::template dequantize<RawPackedValue>(
                      raw_input, FloatT{0.25}, scalar_dequantized)), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(output.begin(), output.end(), scalar_dequantized.begin()));
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 32, FloatT>::template dequantize<SignedQuantizedValue>(
                      signed_input, FloatT{0.25}, output)), PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Dequantizer<pernix::backend::Scalar, 32, FloatT>::template dequantize<SignedQuantizedValue>(
                      signed_input, FloatT{0.25}, scalar_dequantized)), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(output.begin(), output.end(), scalar_dequantized.begin()));
    }
}
#endif

TEST(Avx512FStageTest, Xcr0AndSyntheticCapabilityChecksRequireFullZmmState) {
    using pernix::internal::avx512_state_enabled;
    using pernix::internal::avx512f_usable;
    using namespace pernix::internal::dispatch_registry;
    EXPECT_TRUE(avx512_state_enabled(true, true, 0xE6U));
    EXPECT_FALSE(avx512_state_enabled(false, true, 0xE6U));
    EXPECT_FALSE(avx512_state_enabled(true, false, 0xE6U));
    for (const u64 bit : {0x2U, 0x4U, 0x20U, 0x40U, 0x80U})
        EXPECT_FALSE(avx512_state_enabled(true, true, 0xE6U & ~bit));
    EXPECT_TRUE(avx512f_usable(true, true, true, 0xE6U));
    EXPECT_FALSE(avx512f_usable(false, true, true, 0xE6U));
    EXPECT_FALSE(avx512f_usable(true, true, true, 0x66U));

    const auto* descriptor = find_stage_backend(StageBackend::X86Avx512F);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->capabilities.common.required_cpu_features, CpuAvx512F);
    EXPECT_EQ(descriptor->capabilities.common.min_bit_width, 1);
    EXPECT_EQ(descriptor->capabilities.common.max_bit_width, 32);
    EXPECT_EQ(descriptor->capabilities.operations, StageQuantization | StageDequantization);
    EXPECT_EQ(descriptor->capabilities.value_representations,
              StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32);
    EXPECT_FALSE(supports_stage_operation(*descriptor, StagePacking, 12, 64, StageSignedI32));
    EXPECT_FALSE(supports_stage_operation(*descriptor, StageUnpacking, 12, 64, StageRawU32));

    pernix::internal::CpuFeatures avx512f_only{};
    avx512f_only.avx512f = true;
    EXPECT_EQ(stage_runtime_supported(*descriptor, avx512f_only), descriptor->capabilities.common.compiled);
    avx512f_only.avx512f = false;
    avx512f_only.avx512dq = true;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, avx512f_only));
}

TEST(Avx512FStageTest, CpuDetectionUsesTheAvx512dqCpuidBit) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
    int maximum_leaf[4]{};
#if defined(_MSC_VER)
    __cpuidex(maximum_leaf, 0, 0);
#else
    __cpuid_count(0, 0, maximum_leaf[0], maximum_leaf[1], maximum_leaf[2], maximum_leaf[3]);
#endif
    if (static_cast<unsigned int>(maximum_leaf[0]) < 7U) GTEST_SKIP() << "structured extended feature leaf unavailable";

    int feature_leaf[4]{};
#if defined(_MSC_VER)
    __cpuidex(feature_leaf, 7, 0);
#else
    __cpuid_count(7, 0, feature_leaf[0], feature_leaf[1], feature_leaf[2], feature_leaf[3]);
#endif
    const auto detected = pernix::internal::detect_cpu_features_uncached();
    const bool cpuid_avx512dq = (feature_leaf[1] & (1 << 17)) != 0;
    EXPECT_EQ(detected.avx512dq, detected.avx512f && cpuid_avx512dq);
#else
    GTEST_SKIP() << "x86 CPUID is unavailable";
#endif
}

TEST(Avx512FStageTest, QuantizationMatchesScalarForAllWidthsAndRoundingModes) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    verify_quantize_matrix<float>(std::make_index_sequence<32>{});
    verify_quantize_matrix<double>(std::make_index_sequence<32>{});
}

TEST(Avx512FStageTest, QuantizationMatchesScalarWithFlushModesEnabled) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    const MxcsrGuard mxcsr_guard{};
    _mm_setcsr(mxcsr_guard.original | (1U << 15U) | (1U << 6U));
    const std::array<float, 17> input{std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                                      std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
                                      0.0F, -0.0F, 0.5F, -0.5F, 1.5F, -1.5F, 1024.0F, -1024.0F,
                                      std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN(), 16777216.0F, -16777216.0F};
    std::array<SignedQuantizedValue, input.size()> scalar{};
    std::array<SignedQuantizedValue, input.size()> avx512{};
    ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, 25, float>::quantize(input, 1.0F, scalar)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 25, float>::quantize(input, 1.0F, avx512)), PERNIX_STATUS_OK);
    EXPECT_EQ(scalar, avx512);
#else
    GTEST_SKIP() << "MXCSR unavailable";
#endif
}

TEST(Avx512FStageTest, DequantizationCoversSignedAndFullRangeUnsignedForAllWidths) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    verify_dequantize_matrix<float>(std::make_index_sequence<32>{});
    verify_dequantize_matrix<double>(std::make_index_sequence<32>{});
}

TEST(Avx512FStageTest, MaskedTailsHandleEveryVectorRemainder) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
#if defined(__linux__)
    verify_guarded_numeric_tail<float, 16>();
    verify_guarded_numeric_tail<double, 8>();
#else
    GTEST_SKIP() << "Linux guard pages unavailable";
#endif
}

TEST(Avx512FStageTest, InvalidArgumentsDoNotModifyOutput) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    std::array<float, 3> input{1.0F, 2.0F, 3.0F};
    std::array<SignedQuantizedValue, 3> output{17, 17, 17};
    for (const float invalid_scale : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()})
        EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 12, float>::quantize(input, invalid_scale, output)),
                  PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 12, float>::quantize(input, 2.0F,
                                                                              std::span(output).first(2))),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(output, (std::array<SignedQuantizedValue, 3>{17, 17, 17}));
    std::array<RawPackedValue, 3> raw{1U, 2U, 3U};
    std::array<float, 3> decoded{19.0F, 19.0F, 19.0F};
    for (const float invalid_scale : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()})
        EXPECT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 12, float>::template dequantize<RawPackedValue>(
                      raw, invalid_scale, decoded)), PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(decoded, (std::array<float, 3>{19.0F, 19.0F, 19.0F}));

    alignas(64) std::array<std::byte, 64> overlap{};
    const auto overlapping_input = std::span<const float>(reinterpret_cast<const float*>(overlap.data()), 4);
    const auto overlapping_output = std::span<SignedQuantizedValue>(reinterpret_cast<SignedQuantizedValue*>(overlap.data()), 4);
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 12, float>::quantize(overlapping_input, 1.0F, overlapping_output)),
              PERNIX_STATUS_INVALID_ARGUMENT);
}

TEST(Avx512FStageTest, MixedScalarPipelinesWorkForEveryBlockSize) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    verify_pipeline_width_set<64, float>();
    verify_pipeline_width_set<128, float>();
    verify_pipeline_width_set<256, float>();
    verify_pipeline_width_set<512, float>();
    verify_pipeline_width_set<1024, float>();
    verify_pipeline_width_set<64, double>();
    verify_pipeline_width_set<128, double>();
    verify_pipeline_width_set<256, double>();
    verify_pipeline_width_set<512, double>();
    verify_pipeline_width_set<1024, double>();
}

TEST(Avx512FStageTest, MixedPipelinesComposeWithBmi2AndAvx2IntegerStages) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    if (pernix::detail::backend_available<pernix::backend::BMI2>())
        verify_mixed_pipeline<12, 64, float, pernix::backend::BMI2, pernix::backend::BMI2>();
#endif
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    if (pernix::detail::backend_available<pernix::backend::AVX2>())
        verify_mixed_pipeline<12, 64, float, pernix::backend::AVX2, pernix::backend::AVX2>();
#endif
}

#if !defined(PERNIX_BUILD_X86_AVX512F_STAGES)
TEST(Avx512FStageTest, UncompiledStagesReturnUnsupportedImplementation) {
    std::array<float, 4> input{};
    std::array<SignedQuantizedValue, 4> quantized{};
    EXPECT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 8, float>::quantize(input, 1.0F, quantized)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    std::array<float, 4> output{};
    EXPECT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 8, float>::template dequantize<SignedQuantizedValue>(
                  quantized, 1.0F, output)), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
}
#endif

TEST(Avx512FStageTest, OpenMpPolicyMatchesSequentialResults) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512F>()) GTEST_SKIP() << "AVX-512F stage unavailable";
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP executor not compiled";
    std::vector<float> input(32771);
    std::vector<SignedQuantizedValue> sequential(input.size());
    std::vector<SignedQuantizedValue> parallel(input.size());
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<float>(static_cast<int>(index % 101U) - 50) / 7.0F;
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 17, float>::quantize(input, 65535.0F, sequential)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Quantizer<pernix::backend::AVX512F, 17, float>::quantize(
                  input, 65535.0F, parallel, pernix::execution::OpenMP{4})), PERNIX_STATUS_OK);
    EXPECT_EQ(sequential, parallel);
    std::vector<float> sequential_decoded(input.size());
    std::vector<float> parallel_decoded(input.size());
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 17, float>::template dequantize<SignedQuantizedValue>(
                  sequential, 1.0F / 65535.0F, sequential_decoded)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::AVX512F, 17, float>::template dequantize<SignedQuantizedValue>(
                  sequential, 1.0F / 65535.0F, parallel_decoded, pernix::execution::OpenMP{4})), PERNIX_STATUS_OK);
    EXPECT_EQ(sequential_decoded, parallel_decoded);
}
}  // namespace
