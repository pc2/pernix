#include <pernix/detail/implementation_registry.hpp>
#include <pernix/pernix.hpp>

#include <array>
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <validation/oracle.hpp>

#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;
using pernix::internal::dispatch_registry::StageBackend;

constexpr std::array<int, 4> kRoundingModes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
constexpr std::array<std::size_t, 5> kBlockSizes{64, 128, 256, 512, 1024};

struct RoundingGuard {
    int saved = std::fegetround();
    ~RoundingGuard() {
        if (saved != -1) static_cast<void>(std::fesetround(saved));
    }
};

template <unsigned Bits, typename FloatT>
void verify_quantize_width() {
    const std::array<FloatT, 19> values{
        FloatT{0}, -FloatT{0}, FloatT{0.5}, FloatT{-0.5}, FloatT{1.5}, FloatT{-1.5},
        std::nextafter(FloatT{0.5}, FloatT{0}), std::nextafter(FloatT{0.5}, FloatT{1}),
        std::nextafter(FloatT{-0.5}, -FloatT{1}), std::nextafter(FloatT{-0.5}, FloatT{0}),
        std::numeric_limits<FloatT>::infinity(), -std::numeric_limits<FloatT>::infinity(),
        std::numeric_limits<FloatT>::quiet_NaN(), std::numeric_limits<FloatT>::denorm_min(),
        -std::numeric_limits<FloatT>::denorm_min(), std::numeric_limits<FloatT>::max(),
        -std::numeric_limits<FloatT>::max(), FloatT{2.25}, FloatT{-3.75}};
    std::vector<FloatT> input_storage(values.size() + 2U, FloatT{91});
    std::copy(values.begin(), values.end(), input_storage.begin() + 1);
    const std::span<const FloatT> input(input_storage.data() + 1U, values.size());
    constexpr i32 kCanary = 0x5a5a5a5a;
    std::vector<i32> scalar_storage(input.size() + 2U, kCanary);
    std::vector<i32> scalar_backend_storage(input.size() + 2U, kCanary);
    std::vector<i32> neon_storage(input.size() + 2U, kCanary);
    const std::span<i32> scalar(scalar_storage.data() + 1U, input.size());
    const std::span<i32> scalar_backend(scalar_backend_storage.data() + 1U, input.size());
    const std::span<i32> neon(neon_storage.data() + 1U, input.size());
    const RoundingGuard rounding_guard{};
    for (const int mode : kRoundingModes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        for (std::size_t index = 0; index < input.size(); ++index)
            scalar[index] = pernix::validation::quantize_oracle(input[index], FloatT{1}, Bits);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>::quantize(input, FloatT{1}, scalar_backend)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((pernix::Quantizer<pernix::backend::NEON, Bits, FloatT>::quantize(input, FloatT{1}, neon)),
                  PERNIX_STATUS_OK);
        EXPECT_TRUE(std::equal(scalar.begin(), scalar.end(), scalar_backend.begin())) << "Scalar Bits=" << Bits << " mode=" << mode;
        EXPECT_TRUE(std::equal(scalar.begin(), scalar.end(), neon.begin())) << "Bits=" << Bits << " mode=" << mode;
    }
    EXPECT_EQ(scalar_storage.front(), kCanary);
    EXPECT_EQ(scalar_storage.back(), kCanary);
    EXPECT_EQ(scalar_backend_storage.front(), kCanary);
    EXPECT_EQ(scalar_backend_storage.back(), kCanary);
    EXPECT_EQ(neon_storage.front(), kCanary);
    EXPECT_EQ(neon_storage.back(), kCanary);
}

template <typename FloatT, std::size_t... Indices>
void verify_quantize_matrix(std::index_sequence<Indices...>) {
    (verify_quantize_width<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}

template <unsigned Bits, typename FloatT>
void verify_dequantize_width() {
    const std::array<i32, 11> signed_values{std::numeric_limits<i32>::min(), -16777217, -65537, -1, 0, 1,
                                             65535, 65536, 16777217, 2147483000, std::numeric_limits<i32>::max()};
    const std::array<u32, 11> raw_values{0U, 1U, 255U, 65535U, 65536U, 16777217U,
                                         0x7fffffffU, 0x80000000U, 0xffffff00U, 0xfffffffeU, 0xffffffffU};
    constexpr FloatT kScale = FloatT{0.125};
    std::array<FloatT, signed_values.size()> scalar_signed{};
    std::array<FloatT, signed_values.size()> neon_signed{};
    std::array<FloatT, raw_values.size()> scalar_raw{};
    std::array<FloatT, raw_values.size()> neon_raw{};
    for (std::size_t index = 0; index < signed_values.size(); ++index)
        scalar_signed[index] = static_cast<FloatT>(signed_values[index]) * kScale;
    for (std::size_t index = 0; index < raw_values.size(); ++index)
        scalar_raw[index] = static_cast<FloatT>(raw_values[index]) * kScale;
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::NEON, Bits, FloatT>::template dequantize<i32>(signed_values, kScale,
                                                                                                 neon_signed)),
              PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Dequantizer<pernix::backend::NEON, Bits, FloatT>::template dequantize<u32>(raw_values, kScale,
                                                                                                 neon_raw)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_signed, neon_signed);
    EXPECT_EQ(scalar_raw, neon_raw);
}

template <typename FloatT, std::size_t... Indices>
void verify_dequantize_matrix(std::index_sequence<Indices...>) {
    (verify_dequantize_width<static_cast<unsigned>(Indices + 1U), FloatT>(), ...);
}

u32 make_raw_value(const std::size_t index) {
    switch (index % 8U) {
        case 0: return 0U;
        case 1: return 0xffffffffU;
        case 2: return 0x80000000U;
        case 3: return 0x7fffffffU;
        case 4: return 0xaaaaaaaaU;
        case 5: return 0x55555555U;
        case 6: return u32{1} << (index % 32U);
        default: {
            u64 value = static_cast<u64>(index) + 0x9e3779b97f4a7c15ULL;
            value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
            value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
            return static_cast<u32>(value ^ (value >> 31U));
        }
    }
}

template <unsigned Bits, std::size_t BlockBytes>
void verify_integer_stage_configuration() {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    constexpr u32 kBlocks = 3;
    const std::size_t values_count = Layout::values * kBlocks;
    const std::size_t bytes_count = BlockBytes * kBlocks;
    std::vector<u32> raw_storage(values_count + 2U, 0xdeadbeefU);
    std::vector<i32> signed_storage(values_count + 2U, static_cast<i32>(0x5a5a5a5aU));
    const std::span<u32> raw(raw_storage.data() + 1U, values_count);
    const std::span<i32> signed_values(signed_storage.data() + 1U, values_count);
    for (std::size_t index = 0; index < values_count; ++index) {
        raw[index] = make_raw_value(index);
        signed_values[index] = std::bit_cast<i32>(raw[index]);
    }

    std::vector<u8> expected(bytes_count);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    constexpr u8 kCanary = 0xa5U;
    std::vector<u8> packed_raw_storage(bytes_count + 2U, kCanary);
    std::vector<u8> packed_signed_storage(bytes_count + 2U, kCanary);
    const std::span<u8> packed_raw(packed_raw_storage.data() + 1U, bytes_count);
    const std::span<u8> packed_signed(packed_signed_storage.data() + 1U, bytes_count);
    ASSERT_EQ((pernix::Packer<pernix::backend::NEON, Bits, BlockBytes, u32>::pack_blocks(raw, packed_raw, kBlocks)),
              PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Packer<pernix::backend::NEON, Bits, BlockBytes, i32>::pack_blocks(signed_values, packed_signed, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(std::vector<u8>(packed_raw.begin(), packed_raw.end()), expected);
    EXPECT_EQ(std::vector<u8>(packed_signed.begin(), packed_signed.end()), expected);
    EXPECT_EQ(packed_raw_storage.front(), kCanary);
    EXPECT_EQ(packed_raw_storage.back(), kCanary);
    EXPECT_EQ(packed_signed_storage.front(), kCanary);
    EXPECT_EQ(packed_signed_storage.back(), kCanary);

    std::vector<u32> expected_raw(values_count);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, kBlocks, expected_raw));
    std::vector<u8> unaligned_input(bytes_count + 2U, kCanary);
    std::copy(expected.begin(), expected.end(), unaligned_input.begin() + 1);
    std::vector<u32> unpacked_storage(values_count + 2U, 0xabcdefabU);
    const std::span<const u8> packed_input(unaligned_input.data() + 1U, bytes_count);
    const std::span<u32> unpacked(unpacked_storage.data() + 1U, values_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::NEON, Bits, BlockBytes>::unpack_blocks(packed_input, unpacked, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(std::vector<u32>(unpacked.begin(), unpacked.end()), expected_raw);
    EXPECT_EQ(unpacked_storage.front(), 0xabcdefabU);
    EXPECT_EQ(unpacked_storage.back(), 0xabcdefabU);
    EXPECT_EQ(unaligned_input.front(), kCanary);
    EXPECT_EQ(unaligned_input.back(), kCanary);
}

template <std::size_t BlockBytes, std::size_t... Indices>
void verify_integer_widths(std::index_sequence<Indices...>) {
    (verify_integer_stage_configuration<static_cast<unsigned>(Indices + 1U), BlockBytes>(), ...);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT, typename QuantBackend, typename PackBackend>
void verify_pipeline_configuration() {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using Compressor = pernix::StagedCompressor<QuantBackend, PackBackend, pernix::ScalarQuantizationPolicy,
                                                 pernix::ScalarPackingPolicy, Bits, BlockBytes, FloatT>;
    using Decompressor = pernix::StagedDecompressor<PackBackend, QuantBackend, pernix::ScalarUnpackingPolicy,
                                                     pernix::ScalarDequantizationPolicy, Bits, BlockBytes, FloatT>;
    std::vector<FloatT> input(Layout::values);
    for (std::size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<FloatT>(static_cast<int>(index % 47U) - 23) / FloatT{3};
    const FloatT inverse_scale = static_cast<FloatT>(Bits == 1U ? 1 : pernix::validation::signed_maximum(Bits));
    const FloatT scale = FloatT{1} / inverse_scale;
    std::vector<u8> packed(BlockBytes), expected_bytes(BlockBytes);
    ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, Bits, BlockBytes, inverse_scale, expected_bytes));
    ASSERT_EQ(Compressor::compress(input, inverse_scale, packed), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_bytes);
    for (const bool signed_values : {false, true}) {
        std::vector<FloatT> decoded(Layout::values);
        std::vector<FloatT> expected(Layout::values);
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(packed, Bits, BlockBytes, 1, scale, signed_values, expected));
        ASSERT_EQ(Decompressor::decompress(packed, scale, decoded, signed_values), PERNIX_STATUS_OK);
        EXPECT_EQ(decoded, expected);
    }
}

template <std::size_t BlockBytes, typename FloatT, typename QuantBackend, typename PackBackend, std::size_t... Indices>
void verify_pipeline_widths(std::index_sequence<Indices...>) {
    (verify_pipeline_configuration<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT, QuantBackend, PackBackend>(), ...);
}

template <typename FloatT, typename QuantBackend, typename PackBackend>
void verify_pipeline_matrix() {
    verify_pipeline_widths<64, FloatT, QuantBackend, PackBackend>(std::make_index_sequence<32>{});
    verify_pipeline_widths<128, FloatT, QuantBackend, PackBackend>(std::make_index_sequence<32>{});
    verify_pipeline_widths<256, FloatT, QuantBackend, PackBackend>(std::make_index_sequence<32>{});
    verify_pipeline_widths<512, FloatT, QuantBackend, PackBackend>(std::make_index_sequence<32>{});
    verify_pipeline_widths<1024, FloatT, QuantBackend, PackBackend>(std::make_index_sequence<32>{});
}

#if defined(__linux__)
class GuardedRegion {
public:
    explicit GuardedRegion(const std::size_t bytes) {
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) return;
        page_bytes_ = static_cast<std::size_t>(page);
        writable_bytes_ = ((bytes + page_bytes_ - 1U) / page_bytes_) * page_bytes_;
        mapping_bytes_ = writable_bytes_ + page_bytes_;
        region_ = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region_ == MAP_FAILED) return;
        auto* guard = static_cast<std::byte*>(region_) + writable_bytes_;
        if (::mprotect(guard, page_bytes_, PROT_NONE) != 0) {
            ::munmap(region_, mapping_bytes_);
            region_ = MAP_FAILED;
        }
    }
    GuardedRegion(const GuardedRegion&) = delete;
    GuardedRegion& operator=(const GuardedRegion&) = delete;
    ~GuardedRegion() {
        if (region_ != MAP_FAILED) ::munmap(region_, mapping_bytes_);
    }
    bool valid() const noexcept { return region_ != MAP_FAILED; }
    template <typename T>
    std::span<T> end_span(const std::size_t count) const noexcept {
        auto* data = static_cast<std::byte*>(region_) + writable_bytes_ - count * sizeof(T);
        return {reinterpret_cast<T*>(data), count};
    }
private:
    void* region_{MAP_FAILED};
    std::size_t page_bytes_{};
    std::size_t writable_bytes_{};
    std::size_t mapping_bytes_{};
};
#endif

TEST(Arm64NeonStageTest, RegistryAdvertisesAllIndependentStages) {
    const auto* descriptor = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Neon);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_TRUE(descriptor->capabilities.common.compiled);
    EXPECT_TRUE(pernix::detail::backend_implementation<pernix::backend::NEON>::available());
    for (unsigned bits = 1; bits <= 32; ++bits) {
        for (const auto block_bytes : kBlockSizes) {
            for (const auto operation : {pernix::internal::dispatch_registry::StageQuantization,
                                         pernix::internal::dispatch_registry::StageDequantization,
                                         pernix::internal::dispatch_registry::StagePacking,
                                         pernix::internal::dispatch_registry::StageUnpacking}) {
                const u8 representation = operation == pernix::internal::dispatch_registry::StageQuantization
                                             ? static_cast<u8>(pernix::internal::dispatch_registry::StageFloat32 |
                                                                pernix::internal::dispatch_registry::StageSignedI32)
                                         : operation == pernix::internal::dispatch_registry::StageDequantization
                                             ? static_cast<u8>(pernix::internal::dispatch_registry::StageFloat64 |
                                                               pernix::internal::dispatch_registry::StageRawU32)
                                         : operation == pernix::internal::dispatch_registry::StagePacking
                                             ? static_cast<u8>(pernix::internal::dispatch_registry::StageSignedI32 |
                                                               pernix::internal::dispatch_registry::StagePackedBytes)
                                             : static_cast<u8>(pernix::internal::dispatch_registry::StageRawU32 |
                                                               pernix::internal::dispatch_registry::StagePackedBytes);
                EXPECT_TRUE(pernix::internal::dispatch_registry::supports_stage_operation(
                    *descriptor, operation, static_cast<u8>(bits), static_cast<u32>(block_bytes), representation, true, true));
            }
        }
    }
}

TEST(Arm64NeonStageTest, QuantizationMatchesIndependentOracleInEveryRoundingMode) {
    verify_quantize_matrix<float>(std::make_index_sequence<32>{});
    verify_quantize_matrix<double>(std::make_index_sequence<32>{});
}

TEST(Arm64NeonStageTest, DequantizationPreservesSignedAndFullUnsignedValues) {
    verify_dequantize_matrix<float>(std::make_index_sequence<32>{});
    verify_dequantize_matrix<double>(std::make_index_sequence<32>{});
}

TEST(Arm64NeonStageTest, PackingAndUnpackingMatchIndependentBitOracleForAllWidthsAndBlocks) {
    verify_integer_widths<64>(std::make_index_sequence<32>{});
    verify_integer_widths<128>(std::make_index_sequence<32>{});
    verify_integer_widths<256>(std::make_index_sequence<32>{});
    verify_integer_widths<512>(std::make_index_sequence<32>{});
    verify_integer_widths<1024>(std::make_index_sequence<32>{});
}

TEST(Arm64NeonStageTest, MixedAndCompletePipelinesMatchOracleAcrossWidthsAndBlocks) {
    verify_pipeline_matrix<float, pernix::backend::Scalar, pernix::backend::NEON>();
    verify_pipeline_matrix<float, pernix::backend::NEON, pernix::backend::Scalar>();
    verify_pipeline_matrix<float, pernix::backend::NEON, pernix::backend::NEON>();
    verify_pipeline_matrix<double, pernix::backend::Scalar, pernix::backend::NEON>();
    verify_pipeline_matrix<double, pernix::backend::NEON, pernix::backend::Scalar>();
    verify_pipeline_matrix<double, pernix::backend::NEON, pernix::backend::NEON>();
}

TEST(Arm64NeonStageTest, OpenMpBatchResultsMatchSequentialResults) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "AArch64 OpenMP runtime is unavailable";
    constexpr unsigned kBits = 17;
    constexpr std::size_t kBlockBytes = 64;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    constexpr u32 kBlocks = 7;
    std::vector<u32> raw(Layout::values * kBlocks);
    for (std::size_t index = 0; index < raw.size(); ++index) raw[index] = make_raw_value(index);
    std::vector<u8> expected(kBlockBytes * kBlocks), parallel(expected.size());
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, kBits, kBlockBytes, expected));
    pernix::execution::Report report;
    ASSERT_EQ((pernix::Packer<pernix::backend::NEON, kBits, kBlockBytes, u32>::pack_blocks(
                  raw, parallel, kBlocks, pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true},
                  &report)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(parallel, expected);
    EXPECT_EQ(report.requested_threads, 4U);
    std::vector<u32> decoded(raw.size());
    ASSERT_EQ((pernix::Unpacker<pernix::backend::NEON, kBits, kBlockBytes>::unpack_blocks(
                  parallel, decoded, kBlocks, pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0,
                                                                         .force_parallel = true})),
              PERNIX_STATUS_OK);
    std::vector<u32> oracle(raw.size());
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, kBits, kBlockBytes, kBlocks, oracle));
    EXPECT_EQ(decoded, oracle);
}

template <typename FloatT>
void verify_openmp_pipeline_execution() {
    constexpr unsigned kBits = 17;
    constexpr std::size_t kBlockBytes = 64;
    constexpr u32 kBlocks = 7;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    using Compressor = pernix::StagedCompressor<pernix::backend::NEON, pernix::backend::NEON,
                                                pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                kBits, kBlockBytes, FloatT>;
    using Decompressor = pernix::StagedDecompressor<pernix::backend::NEON, pernix::backend::NEON,
                                                    pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                    kBits, kBlockBytes, FloatT>;
    std::vector<FloatT> input(Layout::values * kBlocks);
    for (std::size_t index = 0; index < input.size(); ++index) {
        const auto whole = static_cast<i32>((index * 37U) % 12000U) - 6000;
        input[index] = static_cast<FloatT>(whole) + FloatT{0.5};
    }

    RoundingGuard rounding_guard;
    for (const int mode : {FE_DOWNWARD, FE_UPWARD}) {
        ASSERT_EQ(std::fesetround(mode), 0);
        std::vector<u8> sequential_bytes(kBlockBytes * kBlocks), parallel_bytes(sequential_bytes.size());
        ASSERT_EQ((Compressor::compress_blocks(input, FloatT{1}, sequential_bytes, kBlocks)), PERNIX_STATUS_OK);
        pernix::execution::Report compress_report;
        ASSERT_EQ((Compressor::compress_blocks(
                      input, FloatT{1}, parallel_bytes, kBlocks,
                      pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true},
                      &compress_report)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(parallel_bytes, sequential_bytes);
        EXPECT_EQ(compress_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_EQ(compress_report.requested_threads, 4U);
        EXPECT_EQ(compress_report.actual_threads, 4U);

        std::vector<FloatT> sequential_signed(input.size()), parallel_signed(input.size());
        ASSERT_EQ((Decompressor::decompress_blocks(sequential_bytes, FloatT{1}, sequential_signed, kBlocks, true)),
                  PERNIX_STATUS_OK);
        pernix::execution::Report signed_report;
        ASSERT_EQ((Decompressor::decompress_blocks(
                      parallel_bytes, FloatT{1}, parallel_signed, kBlocks, true,
                      pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true},
                      &signed_report)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(parallel_signed, sequential_signed);
        EXPECT_EQ(signed_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_EQ(signed_report.requested_threads, 2U);
        EXPECT_EQ(signed_report.actual_threads, 2U);

        std::vector<FloatT> sequential_unsigned(input.size()), parallel_unsigned(input.size());
        ASSERT_EQ((Decompressor::decompress_blocks(sequential_bytes, FloatT{1}, sequential_unsigned, kBlocks, false)),
                  PERNIX_STATUS_OK);
        ASSERT_EQ((Decompressor::decompress_blocks(
                      parallel_bytes, FloatT{1}, parallel_unsigned, kBlocks, false,
                      pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true})),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(parallel_unsigned, sequential_unsigned);
    }
}

TEST(Arm64NeonStageTest, OpenMpCompletePipelinesMatchSequentialAndPreserveRoundingMode) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "AArch64 OpenMP runtime is unavailable";
    verify_openmp_pipeline_execution<float>();
    verify_openmp_pipeline_execution<double>();
}

TEST(Arm64NeonStageTest, ConcurrentCallersUseIndependentCompletePipelines) {
    constexpr unsigned kBits = 19;
    constexpr std::size_t kBlockBytes = 64;
    constexpr std::size_t kClients = 4;
    constexpr std::size_t kRepetitions = 8;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    using NeonCompressor = pernix::StagedCompressor<pernix::backend::NEON, pernix::backend::NEON,
                                                     pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                     kBits, kBlockBytes, float>;
    using ScalarCompressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::Scalar,
                                                       pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                       kBits, kBlockBytes, float>;
    using NeonDecompressor = pernix::StagedDecompressor<pernix::backend::NEON, pernix::backend::NEON,
                                                         pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                         kBits, kBlockBytes, float>;
    using ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::Scalar,
                                                           pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                           kBits, kBlockBytes, float>;
    constexpr float kInverseScale = 64.0F;
    constexpr float kScale = 1.0F / kInverseScale;

    std::array<std::vector<float>, kClients> inputs;
    std::array<std::vector<u8>, kClients> expected_bytes;
    std::array<std::vector<float>, kClients> expected_values;
    for (std::size_t client = 0; client < kClients; ++client) {
        inputs[client].resize(Layout::values);
        expected_bytes[client].resize(kBlockBytes);
        expected_values[client].resize(Layout::values);
        for (std::size_t index = 0; index < Layout::values; ++index) {
            const auto code = static_cast<i32>((index * 37U + client * 101U) % 4093U) - 2046;
            inputs[client][index] = static_cast<float>(code) * kScale;
        }
        ASSERT_EQ((ScalarCompressor::compress(inputs[client], kInverseScale, expected_bytes[client])), PERNIX_STATUS_OK);
        ASSERT_EQ((ScalarDecompressor::decompress(expected_bytes[client], kScale, expected_values[client], true)),
                  PERNIX_STATUS_OK);
    }

    std::array<bool, kClients> succeeded{};
    std::array<std::thread, kClients> workers;
    for (std::size_t client = 0; client < kClients; ++client) {
        workers[client] = std::thread([&, client] {
            std::vector<u8> compressed(kBlockBytes);
            std::vector<float> restored(Layout::values);
            bool matches = true;
            for (std::size_t repetition = 0; repetition < kRepetitions && matches; ++repetition) {
                matches = NeonCompressor::compress(inputs[client], kInverseScale, compressed) == PERNIX_STATUS_OK &&
                          compressed == expected_bytes[client] &&
                          NeonDecompressor::decompress(compressed, kScale, restored, true) == PERNIX_STATUS_OK &&
                          restored == expected_values[client];
            }
            succeeded[client] = matches;
        });
    }
    for (auto& worker : workers) worker.join();
    for (const bool success : succeeded) EXPECT_TRUE(success);
}

#if defined(__linux__)
TEST(Arm64NeonStageTest, ExactTailLoadsAndStoresStopAtGuardPages) {
    GuardedRegion input_region(9U * sizeof(float));
    GuardedRegion quantized_region(9U * sizeof(i32));
    ASSERT_TRUE(input_region.valid());
    ASSERT_TRUE(quantized_region.valid());
    auto input = input_region.end_span<float>(9);
    auto quantized = quantized_region.end_span<i32>(9);
    for (std::size_t index = 0; index < input.size(); ++index) input[index] = static_cast<float>(index) / 3.0F;
    ASSERT_EQ((pernix::Quantizer<pernix::backend::NEON, 13, float>::quantize(input, 256.0F, quantized)), PERNIX_STATUS_OK);

    using Layout = pernix::detail::BlockLayout<19, 64>;
    GuardedRegion packed_region(64);
    GuardedRegion values_region(Layout::values * sizeof(u32));
    ASSERT_TRUE(packed_region.valid());
    ASSERT_TRUE(values_region.valid());
    auto packed = packed_region.end_span<u8>(64);
    auto values = values_region.end_span<u32>(Layout::values);
    for (std::size_t index = 0; index < values.size(); ++index) values[index] = make_raw_value(index);
    ASSERT_EQ((pernix::Packer<pernix::backend::NEON, 19, 64, u32>::pack(values, packed)), PERNIX_STATUS_OK);
    std::vector<u32> decoded(Layout::values);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::NEON, 19, 64>::unpack(packed, decoded)), PERNIX_STATUS_OK);
    std::vector<u32> oracle(Layout::values);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(packed, 19, 64, 1, oracle));
    EXPECT_EQ(decoded, oracle);
}
#endif
}  // namespace
#else
TEST(Arm64NeonStageTest, NotBuiltOnThisTarget) {
    GTEST_SKIP() << "independent ARM64 NEON stages are not part of this target";
}
#endif
