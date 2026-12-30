#include <gtest/gtest.h>

#if !defined(__aarch64__)
TEST(Arm64FusionTest, RequiresAArch64) { GTEST_SKIP() << "ARM64 fusion tests require an AArch64 target"; }
#else
#include <pernix/detail/implementation_registry.hpp>
#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include <validation/oracle.hpp>

#if defined(__linux__)
#include <linux/prctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif

namespace {
using namespace pernix::internal::dispatch_registry;
constexpr const auto& kBlockSizes = pernix::detail::supported_block_sizes;

#if defined(__linux__)
class GuardedRegion {
public:
    explicit GuardedRegion(const std::size_t bytes) {
        const long page_result = ::sysconf(_SC_PAGESIZE);
        if (page_result <= 0) return;
        const auto page = static_cast<std::size_t>(page_result);
        const std::size_t writable_pages = (bytes + page - 1U) / page;
        mapping_bytes_ = (writable_pages + 1U) * page;
        mapping_ = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping_ == MAP_FAILED) {
            mapping_ = nullptr;
            return;
        }
        auto* const guard = static_cast<u8*>(mapping_) + writable_pages * page;
        if (::mprotect(guard, page, PROT_NONE) != 0) {
            static_cast<void>(::munmap(mapping_, mapping_bytes_));
            mapping_ = nullptr;
            return;
        }
        data_ = guard - bytes;
    }
    GuardedRegion(const GuardedRegion&) = delete;
    GuardedRegion& operator=(const GuardedRegion&) = delete;
    ~GuardedRegion() { if (mapping_ != nullptr) static_cast<void>(::munmap(mapping_, mapping_bytes_)); }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    u8* data() noexcept { return data_; }

private:
    std::size_t mapping_bytes_ = 0;
    void* mapping_ = nullptr;
    u8* data_ = nullptr;
};
#endif

template <typename FloatT>
FloatT pattern_value(const std::size_t index) {
    switch (index % 17U) {
        case 0: return FloatT{0};
        case 1: return -FloatT{0};
        case 2: return std::numeric_limits<FloatT>::quiet_NaN();
        case 3: return std::numeric_limits<FloatT>::infinity();
        case 4: return -std::numeric_limits<FloatT>::infinity();
        case 5: return std::numeric_limits<FloatT>::max() / FloatT{4};
        case 6: return -std::numeric_limits<FloatT>::max() / FloatT{4};
        case 7: return std::numeric_limits<FloatT>::denorm_min();
        case 8: return -std::numeric_limits<FloatT>::denorm_min();
        case 9: return std::numeric_limits<FloatT>::min();
        case 10: return -std::numeric_limits<FloatT>::min();
        default: {
            const int centered = static_cast<int>((index * 37U + 11U) % 2049U) - 1024;
            return static_cast<FloatT>(centered) / FloatT{128};
        }
    }
}

template <typename FloatT>
void verify_fusion_matrix(const FusionBackendDescriptor& descriptor) {
    ASSERT_TRUE(descriptor.capabilities.compiled);
    ASSERT_TRUE(fusion_backend_available(descriptor.backend));
    ASSERT_NE(descriptor.compress_f32, nullptr);
    ASSERT_NE(descriptor.compress_f64, nullptr);
    ASSERT_NE(descriptor.decompress_f32, nullptr);
    ASSERT_NE(descriptor.decompress_f64, nullptr);

    for (unsigned bits = 1; bits <= 32; ++bits) {
        for (const u32 block_bytes : kBlockSizes) {
            constexpr u32 blocks = 3;
            const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
            const std::size_t value_count = values_per_block * blocks;
            const std::size_t byte_count = static_cast<std::size_t>(block_bytes) * blocks;
            SCOPED_TRACE(::testing::Message() << "backend=" << descriptor.name << " bits=" << bits
                                               << " block_bytes=" << block_bytes << " type=" << typeid(FloatT).name());

            constexpr u8 canary = 0xa5U;
            std::vector<FloatT> input_storage(value_count + 2U, FloatT{91});
            std::span<FloatT> mutable_input(input_storage.data() + 1U, value_count);
            for (std::size_t index = 0; index < value_count; ++index) mutable_input[index] = pattern_value<FloatT>(index);
            const std::span<const FloatT> input(mutable_input);
            std::vector<u8> expected_bytes(byte_count, 0x3cU);
            std::vector<u8> actual_storage(byte_count + 2U, canary);
            std::span<u8> actual_bytes(actual_storage.data() + 1U, byte_count);
            ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{4}, expected_bytes));

            pernix_status status;
            if constexpr (std::is_same_v<FloatT, f32>)
                status = descriptor.compress_f32(static_cast<u8>(bits), block_bytes, input.data(), FloatT{4}, actual_bytes.data(), blocks);
            else
                status = descriptor.compress_f64(static_cast<u8>(bits), block_bytes, input.data(), FloatT{4}, actual_bytes.data(), blocks);
            ASSERT_EQ(status, PERNIX_STATUS_OK);
            EXPECT_TRUE(std::equal(expected_bytes.begin(), expected_bytes.end(), actual_bytes.begin()));
            EXPECT_EQ(actual_storage.front(), canary);
            EXPECT_EQ(actual_storage.back(), canary);
            EXPECT_EQ(input_storage.front(), FloatT{91});
            EXPECT_EQ(input_storage.back(), FloatT{91});

            for (const bool sign_values : {true, false}) {
                std::vector<FloatT> expected_values(value_count);
                std::vector<FloatT> decoded_storage(value_count + 2U, std::numeric_limits<FloatT>::lowest());
                std::span<FloatT> decoded(decoded_storage.data() + 1U, value_count);
                ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected_bytes, bits, block_bytes, blocks,
                                                                           FloatT{0.25}, sign_values, expected_values));
                if constexpr (std::is_same_v<FloatT, f32>)
                    status = descriptor.decompress_f32(static_cast<u8>(bits), block_bytes, actual_bytes.data(), FloatT{0.25},
                                                        decoded.data(), blocks, sign_values);
                else
                    status = descriptor.decompress_f64(static_cast<u8>(bits), block_bytes, actual_bytes.data(), FloatT{0.25},
                                                        decoded.data(), blocks, sign_values);
                ASSERT_EQ(status, PERNIX_STATUS_OK);
                EXPECT_TRUE(std::equal(expected_values.begin(), expected_values.end(), decoded.begin()))
                    << "signed=" << sign_values;
                EXPECT_EQ(decoded_storage.front(), std::numeric_limits<FloatT>::lowest());
                EXPECT_EQ(decoded_storage.back(), std::numeric_limits<FloatT>::lowest());
            }
        }
    }
}

template <typename FloatT>
void verify_fusion_rounding(const FusionBackendDescriptor& descriptor) {
    constexpr u8 bits = 12;
    constexpr u32 block_bytes = 64;
    constexpr std::size_t values = static_cast<std::size_t>(block_bytes) * 8U / bits;
    const std::array<int, 4> modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const int original = std::fegetround();
    ASSERT_NE(original, -1);
    struct Restore { int mode; ~Restore() { static_cast<void>(std::fesetround(mode)); } } restore{original};

    std::vector<FloatT> input(values);
    for (std::size_t index = 0; index < values; ++index) {
        const int base = static_cast<int>((index * 29U + 7U) % 101U) - 50;
        const FloatT tie = index % 2U == 0U ? FloatT{0.5} : FloatT{-0.5};
        input[index] = (static_cast<FloatT>(base) + tie) / FloatT{8};
    }
    for (const int mode : modes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        std::vector<u8> expected(block_bytes), actual(block_bytes, 0xa5U);
        ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{8}, expected));
        pernix_status status;
        if constexpr (std::is_same_v<FloatT, f32>)
            status = descriptor.compress_f32(bits, block_bytes, input.data(), FloatT{8}, actual.data(), 1);
        else
            status = descriptor.compress_f64(bits, block_bytes, input.data(), FloatT{8}, actual.data(), 1);
        ASSERT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(actual, expected) << "rounding mode=" << mode;

        std::vector<FloatT> expected_output(values), actual_output(values);
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected, bits, block_bytes, 1, FloatT{0.125},
                                                                   true, expected_output));
        if constexpr (std::is_same_v<FloatT, f32>)
            status = descriptor.decompress_f32(bits, block_bytes, expected.data(), FloatT{0.125}, actual_output.data(), 1, true);
        else
            status = descriptor.decompress_f64(bits, block_bytes, expected.data(), FloatT{0.125}, actual_output.data(), 1, true);
        ASSERT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(actual_output, expected_output) << "rounding mode=" << mode;
    }
}

template <typename BackendTag>
struct BuiltinPipeline;

struct CountingQuantizationPolicy {
    inline static unsigned calls = 0;

    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<pernix::detail::SignedQuantizedValue> output) {
        ++calls;
        return pernix::Quantizer<BackendTag, Bits, FloatT>::quantize(input, inverse_scale, output);
    }
};

template <>
struct BuiltinPipeline<pernix::backend::NEON> {
    template <typename FloatT>
    using Type = pernix::Pipeline<pernix::backend::NEON, 12, 64, FloatT,
        pernix::backend::NEON, pernix::backend::NEON, pernix::ScalarQuantizationPolicy,
        pernix::ScalarPackingPolicy, pernix::backend::NEON, pernix::backend::NEON,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
};
template <>
struct BuiltinPipeline<pernix::backend::SVE> {
    template <typename FloatT>
    using Type = pernix::Pipeline<pernix::backend::SVE, 12, 64, FloatT,
        pernix::backend::SVE, pernix::backend::SVE, pernix::ScalarQuantizationPolicy,
        pernix::ScalarPackingPolicy, pernix::backend::SVE, pernix::backend::SVE,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
};
template <>
struct BuiltinPipeline<pernix::backend::SVE2> {
    template <typename FloatT>
    using Type = pernix::Pipeline<pernix::backend::SVE, 12, 64, FloatT,
        pernix::backend::SVE, pernix::backend::SVE2, pernix::ScalarQuantizationPolicy,
        pernix::ScalarPackingPolicy, pernix::backend::SVE2, pernix::backend::SVE,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
};

template <typename BackendTag, typename FloatT>
void verify_pipeline_reporting(const FusionBackend backend) {
    using Pipeline = typename BuiltinPipeline<BackendTag>::template Type<FloatT>;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8U / 12U;
    constexpr u32 blocks = 17;
    std::vector<FloatT> input(values * blocks);
    for (std::size_t index = 0; index < input.size(); ++index) input[index] = pattern_value<FloatT>(index);
    std::vector<u8> expected(block_bytes * blocks), packed(block_bytes * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, 12, block_bytes, FloatT{4}, expected));
    pernix::PipelineReport report{};
    ASSERT_EQ(Pipeline::compress_blocks(input, FloatT{4}, packed, blocks, pernix::PipelineStrategy::Fused,
                                         pernix::execution::Sequential{}, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::None);

    std::vector<FloatT> decoded(values * blocks), decoded_expected(values * blocks);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected, 12, block_bytes, blocks, FloatT{0.25},
                                                               true, decoded_expected));
    ASSERT_EQ(Pipeline::decompress_blocks(packed, FloatT{0.25}, decoded, blocks, true,
                                           pernix::PipelineStrategy::Fused, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(decoded, decoded_expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);

    std::vector<u8> staged(block_bytes * blocks);
    ASSERT_EQ(Pipeline::compress_blocks(input, FloatT{4}, staged, blocks, pernix::PipelineStrategy::Staged),
              PERNIX_STATUS_OK);
    EXPECT_EQ(staged, packed);

    if (pernix::execution::openmp_available()) {
        for (const unsigned requested_threads : {1U, 2U, 4U, 8U}) {
            const pernix::execution::OpenMP policy{requested_threads, 0, true};
            std::vector<u8> parallel_bytes(block_bytes * blocks, 0xa5U);
            ASSERT_EQ(Pipeline::compress_blocks(input, FloatT{4}, parallel_bytes, blocks,
                pernix::PipelineStrategy::Fused, policy, &report), PERNIX_STATUS_OK);
            EXPECT_EQ(parallel_bytes, packed);
            EXPECT_EQ(report.actual, pernix::PipelineStrategy::Fused);
            EXPECT_EQ(report.execution.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
            EXPECT_GE(report.execution.actual_threads, 1U);
            EXPECT_LE(report.execution.actual_threads, std::min(requested_threads, blocks));

            for (const bool sign_values : {true, false}) {
                std::vector<FloatT> parallel_values(values * blocks);
                ASSERT_EQ(Pipeline::decompress_blocks(parallel_bytes, FloatT{0.25}, parallel_values, blocks, sign_values,
                    pernix::PipelineStrategy::Fused, policy, &report), PERNIX_STATUS_OK);
                std::vector<FloatT> expected_values(values * blocks);
                ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(packed, 12, block_bytes, blocks,
                    FloatT{0.25}, sign_values, expected_values));
                EXPECT_EQ(parallel_values, expected_values);
                EXPECT_EQ(report.execution.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
                EXPECT_LE(report.execution.actual_threads, std::min(requested_threads, blocks));
            }
        }
    }
    static_cast<void>(backend);
}

template <typename QuantBackend, typename PackBackend, typename FloatT>
void verify_staged_compression(const std::span<const FloatT> input, const std::span<u8> output,
                               const u32 blocks) {
    using Staged = pernix::StagedCompressor<QuantBackend, PackBackend, pernix::ScalarQuantizationPolicy,
        pernix::ScalarPackingPolicy, 12, 64, FloatT>;
    ASSERT_EQ(Staged::compress_blocks(input, FloatT{4}, output, blocks), PERNIX_STATUS_OK);
}

template <typename UnpackBackend, typename DequantBackend, typename FloatT>
void verify_staged_decompression(const std::span<const u8> input, const std::vector<FloatT>& expected,
                                 const bool sign_values, const u32 blocks) {
    using Staged = pernix::StagedDecompressor<UnpackBackend, DequantBackend, pernix::ScalarUnpackingPolicy,
        pernix::ScalarDequantizationPolicy, 12, 64, FloatT>;
    std::vector<FloatT> actual(expected.size());
    ASSERT_EQ(Staged::decompress_blocks(input, FloatT{0.25}, actual, blocks, sign_values), PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected);
}

template <typename FloatT>
void verify_staged_cross_vector_references(const std::span<const FloatT> input,
                                            const std::span<const u8> packed,
                                            const u32 blocks) {
    std::vector<u8> staged(packed.size());
    verify_staged_compression<pernix::backend::Scalar, pernix::backend::Scalar>(input, staged, blocks);
    EXPECT_TRUE(std::equal(staged.begin(), staged.end(), packed.begin()));
    verify_staged_compression<pernix::backend::NEON, pernix::backend::NEON>(input, staged, blocks);
    EXPECT_TRUE(std::equal(staged.begin(), staged.end(), packed.begin()));
    verify_staged_compression<pernix::backend::SVE, pernix::backend::SVE>(input, staged, blocks);
    EXPECT_TRUE(std::equal(staged.begin(), staged.end(), packed.begin()));
    verify_staged_compression<pernix::backend::SVE, pernix::backend::SVE2>(input, staged, blocks);
    EXPECT_TRUE(std::equal(staged.begin(), staged.end(), packed.begin()));

    for (const bool sign_values : {true, false}) {
        std::vector<FloatT> expected(input.size());
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(packed, 12, 64, blocks, FloatT{0.25},
                                                                   sign_values, expected));
        verify_staged_decompression<pernix::backend::Scalar, pernix::backend::Scalar>(packed, expected,
                                                                                       sign_values, blocks);
        verify_staged_decompression<pernix::backend::NEON, pernix::backend::NEON>(packed, expected,
                                                                                    sign_values, blocks);
        verify_staged_decompression<pernix::backend::SVE, pernix::backend::SVE>(packed, expected,
                                                                                 sign_values, blocks);
        verify_staged_decompression<pernix::backend::SVE2, pernix::backend::SVE>(packed, expected,
                                                                                  sign_values, blocks);
    }
}

template <typename FloatT>
void verify_fusion_artifact_type(const std::array<const FusionBackendDescriptor*, 3>& descriptors,
                                 std::ifstream* reader, std::ofstream* writer, std::uint64_t& fingerprint) {
    constexpr u32 blocks = 3;
    constexpr std::array<u8, 7> widths{1, 3, 7, 12, 25, 31, 32};
    constexpr std::array<u32, 3> block_sizes{64, 256, 1024};
    for (const u8 bits : widths) {
        for (const u32 block_bytes : block_sizes) {
            const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
            const std::size_t value_count = values_per_block * blocks;
            const std::size_t byte_count = static_cast<std::size_t>(block_bytes) * blocks;
            std::vector<FloatT> input(value_count);
            for (std::size_t index = 0; index < value_count; ++index)
                input[index] = pattern_value<FloatT>(index + bits * 13U + block_bytes);
            std::vector<u8> oracle_bytes(byte_count);
            ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, bits, block_bytes, FloatT{4}, oracle_bytes));

            std::vector<u8> reference(byte_count);
            if (writer != nullptr) {
                reference = oracle_bytes;
                writer->write(reinterpret_cast<const char*>(reference.data()), static_cast<std::streamsize>(reference.size()));
                ASSERT_TRUE(writer->good());
            } else {
                ASSERT_NE(reader, nullptr);
                reader->read(reinterpret_cast<char*>(reference.data()), static_cast<std::streamsize>(reference.size()));
                ASSERT_EQ(reader->gcount(), static_cast<std::streamsize>(reference.size()));
                EXPECT_EQ(reference, oracle_bytes);
            }
            for (const u8 byte : reference) {
                fingerprint ^= byte;
                fingerprint *= 1099511628211ULL;
            }

            for (const auto* descriptor : descriptors) {
                ASSERT_NE(descriptor, nullptr);
                if (!pernix::internal::dispatch_registry::fusion_backend_available(descriptor->backend)) continue;
                std::vector<u8> actual(byte_count, 0xa5U);
                pernix_status status;
                if constexpr (std::is_same_v<FloatT, f32>)
                    status = descriptor->compress_f32(bits, block_bytes, input.data(), FloatT{4}, actual.data(), blocks);
                else
                    status = descriptor->compress_f64(bits, block_bytes, input.data(), FloatT{4}, actual.data(), blocks);
                ASSERT_EQ(status, PERNIX_STATUS_OK) << descriptor->name;
                EXPECT_EQ(actual, reference) << descriptor->name << " bits=" << static_cast<unsigned>(bits)
                                             << " block_bytes=" << block_bytes;

                for (const bool sign_values : {true, false}) {
                    std::vector<FloatT> expected(value_count);
                    ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(reference, bits, block_bytes, blocks,
                        FloatT{0.25}, sign_values, expected));
                    std::vector<FloatT> decoded(value_count);
                    if constexpr (std::is_same_v<FloatT, f32>)
                        status = descriptor->decompress_f32(bits, block_bytes, reference.data(), FloatT{0.25},
                            decoded.data(), blocks, sign_values);
                    else
                        status = descriptor->decompress_f64(bits, block_bytes, reference.data(), FloatT{0.25},
                            decoded.data(), blocks, sign_values);
                    ASSERT_EQ(status, PERNIX_STATUS_OK) << descriptor->name;
                    EXPECT_EQ(decoded, expected) << descriptor->name << " signed=" << sign_values;
                }
            }
        }
    }
}

TEST(Arm64FusionTest, DescriptorsReportStagePairsAndCapabilities) {
    const auto* neon = find_fusion_backend(FusionBackend::Arm64NeonNeon);
    const auto* sve = find_fusion_backend(FusionBackend::Arm64SveSve);
    const auto* sve2 = find_fusion_backend(FusionBackend::Arm64SveSve2);
    ASSERT_NE(neon, nullptr);
    ASSERT_NE(sve, nullptr);
    ASSERT_NE(sve2, nullptr);
    EXPECT_EQ(neon->quantize_backend, StageBackend::Arm64Neon);
    EXPECT_EQ(neon->pack_backend, StageBackend::Arm64Neon);
    EXPECT_EQ(sve->quantize_backend, StageBackend::Arm64Sve);
    EXPECT_EQ(sve->pack_backend, StageBackend::Arm64Sve);
    EXPECT_EQ(sve2->quantize_backend, StageBackend::Arm64Sve);
    EXPECT_EQ(sve2->pack_backend, StageBackend::Arm64Sve2);
    EXPECT_EQ(sve2->capabilities.required_cpu_features, CpuSve | CpuSve2);
    for (const auto* descriptor : {neon, sve, sve2}) {
        EXPECT_EQ(descriptor->capabilities.min_bit_width, 1U);
        EXPECT_EQ(descriptor->capabilities.max_bit_width, 32U);
        EXPECT_EQ(descriptor->capabilities.block_size_mask, kSupportedBlockSizeMask);
        EXPECT_TRUE(descriptor->capabilities.batch);
        EXPECT_TRUE(descriptor->capabilities.thread_safe);
        EXPECT_TRUE((descriptor->operations_and_types & CapabilityF32) != 0);
        EXPECT_TRUE((descriptor->operations_and_types & CapabilityF64) != 0);
        EXPECT_TRUE((descriptor->operations_and_types & CapabilitySignedValues) != 0);
        EXPECT_TRUE((descriptor->operations_and_types & CapabilityUnsignedValues) != 0);
    }
}

TEST(Arm64FusionTest, NeonMatchesOracleAcrossWidthsBlocksTypesAndSignModes) {
    const auto* descriptor = find_fusion_backend(FusionBackend::Arm64NeonNeon);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend)) GTEST_SKIP() << "NEON fusion is unavailable on this CPU profile";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(Arm64FusionTest, SveMatchesOracleAcrossWidthsBlocksTypesAndSignModes) {
    const auto* descriptor = find_fusion_backend(FusionBackend::Arm64SveSve);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend)) GTEST_SKIP() << "baseline SVE fusion is unavailable on this CPU profile";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(Arm64FusionTest, SveSve2MatchesOracleAcrossWidthsBlocksTypesAndSignModes) {
    const auto* descriptor = find_fusion_backend(FusionBackend::Arm64SveSve2);
    ASSERT_NE(descriptor, nullptr);
    if (!fusion_backend_available(descriptor->backend)) GTEST_SKIP() << "SVE/SVE2 fusion is unavailable on this CPU profile";
    verify_fusion_matrix<f32>(*descriptor);
    verify_fusion_matrix<f64>(*descriptor);
}

TEST(Arm64FusionTest, FusedNumericalStagesRespectAllRoundingModes) {
    for (const auto backend : {FusionBackend::Arm64NeonNeon, FusionBackend::Arm64SveSve, FusionBackend::Arm64SveSve2}) {
        const auto* descriptor = find_fusion_backend(backend);
        ASSERT_NE(descriptor, nullptr);
        if (!fusion_backend_available(backend)) continue;
        verify_fusion_rounding<f32>(*descriptor);
        verify_fusion_rounding<f64>(*descriptor);
    }
}

TEST(Arm64FusionTest, FusedMemoryAccessStopsAtGuardPages) {
#if defined(__linux__)
    const std::array<FusionBackend, 3> backends{
        FusionBackend::Arm64NeonNeon, FusionBackend::Arm64SveSve, FusionBackend::Arm64SveSve2};
    for (const FusionBackend backend : backends) {
        const auto* descriptor = find_fusion_backend(backend);
        ASSERT_NE(descriptor, nullptr);
        if (!fusion_backend_available(backend)) continue;
        for (const u8 bits : {u8{1}, u8{3}, u8{7}, u8{31}, u8{32}}) {
            for (const u32 block_bytes : kBlockSizes) {
                const std::size_t values = static_cast<std::size_t>(block_bytes) * 8U / bits;
                for (const bool use_double : {false, true}) {
                    const std::size_t element_size = use_double ? sizeof(f64) : sizeof(f32);
                    GuardedRegion input(values * element_size);
                    GuardedRegion packed(block_bytes);
                    GuardedRegion decoded(values * element_size);
                    ASSERT_TRUE(input && packed && decoded);
                    if (use_double) {
                        auto* values_input = reinterpret_cast<f64*>(input.data());
                        auto* values_output = reinterpret_cast<f64*>(decoded.data());
                        std::vector<f64> expected(values);
                        for (std::size_t index = 0; index < values; ++index)
                            values_input[index] = static_cast<f64>(static_cast<int>(index % 97U) - 48) / 16.0;
                        ASSERT_EQ(descriptor->compress_f64(bits, block_bytes, values_input, f64{8}, packed.data(), 1), PERNIX_STATUS_OK);
                        ASSERT_TRUE(pernix::validation::dequantize_oracle<f64>(
                            std::span<const u8>(packed.data(), block_bytes), bits, block_bytes, 1, f64{0.125}, true, expected));
                        ASSERT_EQ(descriptor->decompress_f64(bits, block_bytes, packed.data(), f64{0.125}, values_output, 1, true),
                                  PERNIX_STATUS_OK);
                        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), values_output));
                    } else {
                        auto* values_input = reinterpret_cast<f32*>(input.data());
                        auto* values_output = reinterpret_cast<f32*>(decoded.data());
                        std::vector<f32> expected(values);
                        for (std::size_t index = 0; index < values; ++index)
                            values_input[index] = static_cast<f32>(static_cast<int>(index % 97U) - 48) / 16.0F;
                        ASSERT_EQ(descriptor->compress_f32(bits, block_bytes, values_input, f32{8}, packed.data(), 1), PERNIX_STATUS_OK);
                        ASSERT_TRUE(pernix::validation::dequantize_oracle<f32>(
                            std::span<const u8>(packed.data(), block_bytes), bits, block_bytes, 1, f32{0.125}, true, expected));
                        ASSERT_EQ(descriptor->decompress_f32(bits, block_bytes, packed.data(), f32{0.125}, values_output, 1, true),
                                  PERNIX_STATUS_OK);
                        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), values_output));
                    }
                }
            }
        }
    }
#else
    GTEST_SKIP() << "Linux guard pages are unavailable";
#endif
}

#if defined(PERNIX_BUILD_ARM64_SVE_FUSION) && defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION)
TEST(Arm64FusionTest, CrossVectorLengthArtifactsMatchAndDecode) {
    const auto* neon = find_fusion_backend(FusionBackend::Arm64NeonNeon);
    const auto* sve = find_fusion_backend(FusionBackend::Arm64SveSve);
    const auto* sve2 = find_fusion_backend(FusionBackend::Arm64SveSve2);
    ASSERT_NE(neon, nullptr);
    ASSERT_NE(sve, nullptr);
    ASSERT_NE(sve2, nullptr);
    if (!fusion_backend_available(FusionBackend::Arm64SveSve) ||
        !fusion_backend_available(FusionBackend::Arm64SveSve2))
        GTEST_SKIP() << "SVE and SVE2 fusion are required for cross-vector-length validation";

    const char* const path = std::getenv("PERNIX_ARM_FUSION_INTEROP_FILE");
    const char* const mode = std::getenv("PERNIX_ARM_FUSION_INTEROP_MODE");
    if (path == nullptr && mode == nullptr)
        GTEST_SKIP() << "cross-vector-length fusion artifacts are exercised by the dedicated vector-length matrix";
    ASSERT_NE(path, nullptr);
    ASSERT_NE(mode, nullptr);
    const bool writing = std::string(mode) == "write";
    ASSERT_TRUE(writing || std::string(mode) == "read");

    std::size_t actual_vl = 0;
#if defined(__linux__) && defined(PR_SVE_GET_VL) && defined(PR_SVE_VL_LEN_MASK)
    const int configured = ::prctl(PR_SVE_GET_VL);
    ASSERT_GE(configured, 0);
    actual_vl = static_cast<std::size_t>(configured & PR_SVE_VL_LEN_MASK);
#endif
    ASSERT_GE(actual_vl, 16U);
    ASSERT_LE(actual_vl, 256U);
    ASSERT_EQ(actual_vl % 16U, 0U);
    std::cout << "ARM_FUSION_ACTUAL_VL_BYTES=" << actual_vl << '\n';

    std::ifstream reader;
    std::ofstream writer;
    if (writing) {
        writer.open(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(writer.is_open());
    } else {
        reader.open(path, std::ios::binary);
        ASSERT_TRUE(reader.is_open());
    }
    const std::array<const FusionBackendDescriptor*, 3> descriptors{neon, sve, sve2};
    std::uint64_t fingerprint = 14695981039346656037ULL;
    verify_fusion_artifact_type<f32>(descriptors, writing ? nullptr : &reader, writing ? &writer : nullptr, fingerprint);
    verify_fusion_artifact_type<f64>(descriptors, writing ? nullptr : &reader, writing ? &writer : nullptr, fingerprint);
    if (writing) {
        writer.flush();
        ASSERT_TRUE(writer.good());
        writer.close();
    } else {
        EXPECT_EQ(reader.peek(), std::char_traits<char>::eof());
    }

    constexpr u32 blocks = 3;
    constexpr std::size_t value_count = static_cast<std::size_t>(64U * 8U / 12U) * blocks;
    std::vector<f32> input_f32(value_count);
    std::vector<f64> input_f64(value_count);
    for (std::size_t index = 0; index < value_count; ++index) {
        input_f32[index] = pattern_value<f32>(index + 29U);
        input_f64[index] = pattern_value<f64>(index + 29U);
    }
    std::vector<u8> expected_f32(64U * blocks), expected_f64(64U * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<f32>(input_f32, 12, 64, 4.0F, expected_f32));
    ASSERT_TRUE(pernix::validation::compress_oracle<f64>(input_f64, 12, 64, 4.0, expected_f64));
    verify_staged_cross_vector_references<f32>(input_f32, expected_f32, blocks);
    verify_staged_cross_vector_references<f64>(input_f64, expected_f64, blocks);

    std::cout << "ARM_FUSION_INTEROP_HASH=" << std::hex << fingerprint << std::dec << '\n';
}
#endif

#if defined(PERNIX_BUILD_ARM64_NEON_FUSION)
TEST(Arm64FusionTest, UnsupportedFusedRequestsPreserveOutput) {
    const auto* neon = find_fusion_backend(FusionBackend::Arm64NeonNeon);
    const auto* sve = find_fusion_backend(FusionBackend::Arm64SveSve);
    const auto* sve2 = find_fusion_backend(FusionBackend::Arm64SveSve2);
    ASSERT_NE(neon, nullptr);
    ASSERT_NE(sve, nullptr);
    ASSERT_NE(sve2, nullptr);
    const char* const cpu_profile = std::getenv("PERNIX_QEMU_CPU");
    if (cpu_profile != nullptr && std::string(cpu_profile) == "cortex-a72") {
        EXPECT_TRUE(fusion_backend_available(FusionBackend::Arm64NeonNeon));
        EXPECT_FALSE(fusion_backend_available(FusionBackend::Arm64SveSve));
        EXPECT_FALSE(fusion_backend_available(FusionBackend::Arm64SveSve2));
    } else if (cpu_profile != nullptr && std::string(cpu_profile) == "a64fx") {
        EXPECT_TRUE(fusion_backend_available(FusionBackend::Arm64NeonNeon));
        EXPECT_TRUE(fusion_backend_available(FusionBackend::Arm64SveSve));
        EXPECT_FALSE(fusion_backend_available(FusionBackend::Arm64SveSve2));
    }
    constexpr std::size_t values = static_cast<std::size_t>(64U * 8U) / 12U;
    std::vector<f32> input(values, 0.25F);
    std::vector<u8> output(64, 0xa5U);
    const auto verify_request = [&](const FusionBackend backend, const auto& invoke) {
        const auto* descriptor = find_fusion_backend(backend);
        ASSERT_NE(descriptor, nullptr);
        if (fusion_backend_available(backend)) return;
        output.assign(64, 0xa5U);
        pernix::PipelineReport report{};
        EXPECT_EQ(invoke(input, output, report), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::CpuFeaturesUnavailable);
        EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](const u8 value) { return value == 0xa5U; }));
    };

    using NeonPipeline = typename BuiltinPipeline<pernix::backend::NEON>::template Type<f32>;
    using SvePipeline = typename BuiltinPipeline<pernix::backend::SVE>::template Type<f32>;
    using Sve2Pipeline = typename BuiltinPipeline<pernix::backend::SVE2>::template Type<f32>;
    verify_request(FusionBackend::Arm64NeonNeon, [](const auto& source, auto& destination, auto& report) {
        return NeonPipeline::compress_blocks(source, 4.0F, destination, 1, pernix::PipelineStrategy::Fused,
                                              pernix::execution::Sequential{}, &report);
    });
    verify_request(FusionBackend::Arm64SveSve, [](const auto& source, auto& destination, auto& report) {
        return SvePipeline::compress_blocks(source, 4.0F, destination, 1, pernix::PipelineStrategy::Fused,
                                              pernix::execution::Sequential{}, &report);
    });
    verify_request(FusionBackend::Arm64SveSve2, [](const auto& source, auto& destination, auto& report) {
        return Sve2Pipeline::compress_blocks(source, 4.0F, destination, 1, pernix::PipelineStrategy::Fused,
                                               pernix::execution::Sequential{}, &report);
    });
}
#endif

#if defined(__linux__) && defined(PR_SVE_SET_VL) && defined(PR_SVE_GET_VL) && defined(PR_SVE_VL_LEN_MASK) && \
    defined(PERNIX_BUILD_ARM64_SVE_FUSION)
TEST(Arm64FusionTest, WorkerThreadsUseTheirOwnVectorLengths) {
    if (!fusion_backend_available(FusionBackend::Arm64SveSve)) GTEST_SKIP() << "baseline SVE fusion is unavailable";
    constexpr std::array<unsigned long, 2> requested_vl{16UL, 48UL};
    constexpr unsigned bits = 13;
    constexpr u32 block_bytes = 128;
    constexpr u32 blocks = 3;
    constexpr std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / bits;
    constexpr std::size_t value_count = values_per_block * blocks;
    struct WorkerResult {
        int set_result = -1;
        int get_result = -1;
        pernix_status compress_status = PERNIX_STATUS_INVALID_ARGUMENT;
        pernix_status signed_status = PERNIX_STATUS_INVALID_ARGUMENT;
        pernix_status unsigned_status = PERNIX_STATUS_INVALID_ARGUMENT;
        std::vector<u8> packed = std::vector<u8>(block_bytes * blocks);
        std::vector<f32> signed_values = std::vector<f32>(value_count);
        std::vector<f32> unsigned_values = std::vector<f32>(value_count);
    };
    std::vector<f32> input(value_count);
    for (std::size_t index = 0; index < value_count; ++index)
        input[index] = static_cast<f32>(static_cast<int>(index * 17U % 257U) - 128) / 16.0F;
    std::vector<u8> expected_bytes(block_bytes * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<f32>(input, bits, block_bytes, 8.0F, expected_bytes));
    std::array<std::vector<f32>, 2> expected_values{std::vector<f32>(value_count), std::vector<f32>(value_count)};
    ASSERT_TRUE(pernix::validation::dequantize_oracle<f32>(expected_bytes, bits, block_bytes, blocks, 0.125F, true,
                                                            expected_values[0]));
    ASSERT_TRUE(pernix::validation::dequantize_oracle<f32>(expected_bytes, bits, block_bytes, blocks, 0.125F, false,
                                                            expected_values[1]));

    std::array<WorkerResult, 2> results;
    std::array<std::thread, 2> workers;
    for (std::size_t worker = 0; worker < workers.size(); ++worker) {
        workers[worker] = std::thread([&, worker] {
            auto& result = results[worker];
            result.set_result = ::prctl(PR_SVE_SET_VL, requested_vl[worker], 0UL, 0UL, 0UL);
            if (result.set_result < 0) return;
            result.get_result = ::prctl(PR_SVE_GET_VL);
            if (result.get_result < 0) return;
            const auto* descriptor = find_fusion_backend(FusionBackend::Arm64SveSve);
            result.compress_status = descriptor->compress_f32(bits, block_bytes, input.data(), 8.0F,
                                                                result.packed.data(), blocks);
            if (result.compress_status != PERNIX_STATUS_OK) return;
            result.signed_status = descriptor->decompress_f32(bits, block_bytes, result.packed.data(), 0.125F,
                result.signed_values.data(), blocks, true);
            result.unsigned_status = descriptor->decompress_f32(bits, block_bytes, result.packed.data(), 0.125F,
                result.unsigned_values.data(), blocks, false);
        });
    }
    for (auto& worker : workers) worker.join();
    if (results[0].set_result < 0 || results[1].set_result < 0 ||
        results[0].get_result < 0 || results[1].get_result < 0)
        GTEST_SKIP() << "Linux/QEMU does not support worker-local SVE vector-length changes";
    const std::size_t actual0 = static_cast<std::size_t>(results[0].get_result & PR_SVE_VL_LEN_MASK);
    const std::size_t actual1 = static_cast<std::size_t>(results[1].get_result & PR_SVE_VL_LEN_MASK);
    if (actual0 == actual1) GTEST_SKIP() << "the current CPU profile does not expose two worker vector lengths";
    EXPECT_EQ(actual0, requested_vl[0]);
    EXPECT_EQ(actual1, requested_vl[1]);
    for (const auto& result : results) {
        EXPECT_EQ(result.compress_status, PERNIX_STATUS_OK);
        EXPECT_EQ(result.signed_status, PERNIX_STATUS_OK);
        EXPECT_EQ(result.unsigned_status, PERNIX_STATUS_OK);
        EXPECT_EQ(result.packed, expected_bytes);
        EXPECT_EQ(result.signed_values, expected_values[0]);
        EXPECT_EQ(result.unsigned_values, expected_values[1]);
    }
    std::cout << "ARM_FUSION_WORKER_VL_BYTES=" << actual0 << ',' << actual1 << '\n';
}
#endif

#if defined(PERNIX_BUILD_ARM64_NEON_FUSION)
TEST(Arm64FusionTest, NeonPipelineReportsFusionAndPreservesStagedExecution) {
    if (!fusion_backend_available(FusionBackend::Arm64NeonNeon)) GTEST_SKIP() << "NEON fusion is unavailable";
    verify_pipeline_reporting<pernix::backend::NEON, f32>(FusionBackend::Arm64NeonNeon);
    verify_pipeline_reporting<pernix::backend::NEON, f64>(FusionBackend::Arm64NeonNeon);
}

TEST(Arm64FusionTest, CustomStagePolicyUsesTheGenericStagedPath) {
    using Pipeline = pernix::Pipeline<pernix::backend::NEON, 12, 64, f32,
        pernix::backend::NEON, pernix::backend::NEON, CountingQuantizationPolicy,
        pernix::ScalarPackingPolicy, pernix::backend::NEON, pernix::backend::NEON,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
    constexpr std::size_t values = static_cast<std::size_t>(64U * 8U) / 12U;
    std::vector<f32> input(values);
    for (std::size_t index = 0; index < values; ++index) input[index] = pattern_value<f32>(index);
    std::vector<u8> expected(64), actual(64);
    ASSERT_TRUE(pernix::validation::compress_oracle<f32>(input, 12, 64, 4.0F, expected));
    CountingQuantizationPolicy::calls = 0;
    pernix::PipelineReport report{};
    ASSERT_EQ(Pipeline::compress_blocks(input, 4.0F, actual, 1, pernix::PipelineStrategy::Fused, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(report.actual, pernix::PipelineStrategy::Staged);
    EXPECT_EQ(report.fallback, pernix::PipelineFallbackReason::CustomPolicy);
    EXPECT_EQ(CountingQuantizationPolicy::calls, 1U);
}
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_FUSION)
TEST(Arm64FusionTest, SvePipelineReportsFusionAndPreservesStagedExecution) {
    if (!fusion_backend_available(FusionBackend::Arm64SveSve)) GTEST_SKIP() << "baseline SVE fusion is unavailable";
    verify_pipeline_reporting<pernix::backend::SVE, f32>(FusionBackend::Arm64SveSve);
    verify_pipeline_reporting<pernix::backend::SVE, f64>(FusionBackend::Arm64SveSve);
}
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION)
TEST(Arm64FusionTest, SveSve2PipelineReportsFusionAndPreservesStagedExecution) {
    if (!fusion_backend_available(FusionBackend::Arm64SveSve2)) GTEST_SKIP() << "SVE/SVE2 fusion is unavailable";
    verify_pipeline_reporting<pernix::backend::SVE2, f32>(FusionBackend::Arm64SveSve2);
    verify_pipeline_reporting<pernix::backend::SVE2, f64>(FusionBackend::Arm64SveSve2);
}
#endif

}  // namespace
#endif
