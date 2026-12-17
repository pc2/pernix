#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <thread>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <gtest/gtest.h>
#include <validation/oracle.hpp>

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;

u32 make_pattern(const std::size_t index) {
    const u32 walking_bit = u32{1} << (index % 32U);
    switch (index % 8U) {
        case 0:
            return 0;
        case 1:
            return std::numeric_limits<u32>::max();
        case 2:
            return u32{1} << 31U;
        case 3:
            return static_cast<u32>(std::numeric_limits<i32>::max());
        case 4:
            return index % 16U == 4U ? 0xaaaaaaaaU : 0x55555555U;
        case 5:
            return walking_bit;
        case 6:
            return ~walking_bit;
        default: {
            u64 random = static_cast<u64>(index) + 0x9e3779b97f4a7c15ULL;
            random     = (random ^ (random >> 30U)) * 0xbf58476d1ce4e5b9ULL;
            random     = (random ^ (random >> 27U)) * 0x94d049bb133111ebULL;
            return static_cast<u32>(random ^ (random >> 31U));
        }
    }
}

template <unsigned Bits, std::size_t BlockBytes>
void verify_vbmi_pack_unpack_configuration() {
    using Layout                      = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using RawPacker                   = pernix::Packer<pernix::backend::AVX512VBMI, Bits, BlockBytes, RawPackedValue>;
    using SignedPacker                = pernix::Packer<pernix::backend::AVX512VBMI, Bits, BlockBytes, SignedQuantizedValue>;
    using Unpacker                    = pernix::Unpacker<pernix::backend::AVX512VBMI, Bits, BlockBytes>;
    constexpr u32 blocks              = 3;
    constexpr std::size_t value_count = Layout::values * blocks;
    constexpr std::size_t byte_count  = BlockBytes * blocks;
    SCOPED_TRACE(::testing::Message() << "Bits=" << Bits << " BlockBytes=" << BlockBytes);

    std::vector<RawPackedValue> raw_storage(value_count + 2U, 0xdeadbeefU);
    std::vector<SignedQuantizedValue> signed_storage(value_count + 2U, static_cast<i32>(0x5a5a5a5aU));
    const std::span<RawPackedValue> raw(raw_storage.data() + 1U, value_count);
    const std::span<SignedQuantizedValue> signed_values(signed_storage.data() + 1U, value_count);
    for (std::size_t index = 0; index < value_count; ++index) {
        raw[index]           = make_pattern(index);
        signed_values[index] = std::bit_cast<SignedQuantizedValue>(raw[index]);
    }

    std::vector<u8> expected(byte_count), raw_output_storage(byte_count + 2U, 0xa5U), signed_output_storage(byte_count + 2U, 0xa5U);
    const std::span<u8> raw_output(raw_output_storage.data() + 1U, byte_count);
    const std::span<u8> signed_output(signed_output_storage.data() + 1U, byte_count);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    ASSERT_EQ(RawPacker::pack_blocks(raw, raw_output, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(SignedPacker::pack_blocks(signed_values, signed_output, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(raw_output.begin(), raw_output.end(), expected.begin()));
    EXPECT_TRUE(std::equal(signed_output.begin(), signed_output.end(), expected.begin()));
    EXPECT_EQ(raw_output_storage.front(), 0xa5U);
    EXPECT_EQ(raw_output_storage.back(), 0xa5U);
    EXPECT_EQ(signed_output_storage.front(), 0xa5U);
    EXPECT_EQ(signed_output_storage.back(), 0xa5U);
    EXPECT_EQ(raw_storage.front(), 0xdeadbeefU);
    EXPECT_EQ(raw_storage.back(), 0xdeadbeefU);
    EXPECT_EQ(std::bit_cast<u32>(signed_storage.front()), 0x5a5a5a5aU);
    EXPECT_EQ(std::bit_cast<u32>(signed_storage.back()), 0x5a5a5a5aU);

    std::vector<RawPackedValue> expected_values(value_count), unpacked_storage(value_count + 2U, 0xabcdefabU);
    const std::span<RawPackedValue> unpacked(unpacked_storage.data() + 1U, value_count);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, blocks, expected_values));
    ASSERT_EQ(Unpacker::unpack_blocks(expected, unpacked, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(unpacked.begin(), unpacked.end(), expected_values.begin()));
    EXPECT_EQ(unpacked_storage.front(), 0xabcdefabU);
    EXPECT_EQ(unpacked_storage.back(), 0xabcdefabU);

    std::vector<u8> guarded_input(byte_count + 2U, 0xa5U);
    std::copy(expected.begin(), expected.end(), guarded_input.begin() + 1);
    const std::span<const u8> unaligned_input(guarded_input.data() + 1U, byte_count);
    ASSERT_EQ(Unpacker::unpack_blocks(unaligned_input, unpacked, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(unpacked.begin(), unpacked.end(), expected_values.begin()));
    EXPECT_EQ(guarded_input.front(), 0xa5U);
    EXPECT_EQ(guarded_input.back(), 0xa5U);

    std::vector<u8> one_block(BlockBytes, 0xa5U);
    std::vector<RawPackedValue> one_block_values(Layout::values);
    ASSERT_EQ(RawPacker::pack(raw.first(Layout::values), one_block), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(one_block.begin(), one_block.end(), expected.begin()));
    ASSERT_EQ(Unpacker::unpack(one_block, one_block_values), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(one_block_values.begin(), one_block_values.end(), expected_values.begin()));
}

template <std::size_t BlockBytes, std::size_t... WidthIndices>
void verify_vbmi_widths(std::index_sequence<WidthIndices...>) {
    (verify_vbmi_pack_unpack_configuration<static_cast<unsigned>(WidthIndices + 1U), BlockBytes>(), ...);
}

#if defined(__linux__)
class GuardedTailPage {
public:
    explicit GuardedTailPage(const std::size_t required_bytes) {
        const long system_page_size = ::sysconf(_SC_PAGESIZE);
        if (system_page_size <= 0) return;
        guard_bytes_ = static_cast<std::size_t>(system_page_size);
        page_bytes_ = ((required_bytes + guard_bytes_ - 1U) / guard_bytes_) * guard_bytes_;
        mapping_bytes_ = page_bytes_ + guard_bytes_;
        region_ = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region_ == MAP_FAILED) return;
        auto* const inaccessible_page = static_cast<std::byte*>(region_) + page_bytes_;
        if (::mprotect(inaccessible_page, guard_bytes_, PROT_NONE) != 0) {
            ::munmap(region_, mapping_bytes_);
            region_ = MAP_FAILED;
        }
    }

    GuardedTailPage(const GuardedTailPage&) = delete;
    GuardedTailPage& operator=(const GuardedTailPage&) = delete;

    ~GuardedTailPage() {
        if (region_ != MAP_FAILED) ::munmap(region_, mapping_bytes_);
    }

    [[nodiscard]] bool valid() const noexcept { return region_ != MAP_FAILED; }
    [[nodiscard]] std::size_t page_bytes() const noexcept { return page_bytes_; }

    template <typename T>
    [[nodiscard]] std::span<T> ending_at_guard(const std::size_t count) const noexcept {
        const auto bytes = count * sizeof(T);
        auto* const data = static_cast<std::byte*>(region_) + page_bytes_ - bytes;
        return {reinterpret_cast<T*>(data), count};
    }

private:
    void* region_{MAP_FAILED};
    std::size_t page_bytes_{};
    std::size_t guard_bytes_{};
    std::size_t mapping_bytes_{};
};

template <unsigned Bits, std::size_t BlockBytes>
void verify_vbmi_guard_page_configuration() {
    using Layout       = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using RawPacker    = pernix::Packer<pernix::backend::AVX512VBMI, Bits, BlockBytes, RawPackedValue>;
    using SignedPacker = pernix::Packer<pernix::backend::AVX512VBMI, Bits, BlockBytes, SignedQuantizedValue>;
    using Unpacker     = pernix::Unpacker<pernix::backend::AVX512VBMI, Bits, BlockBytes>;
    SCOPED_TRACE(::testing::Message() << "Bits=" << Bits << " BlockBytes=" << BlockBytes);

    GuardedTailPage raw_input_page(Layout::values * sizeof(RawPackedValue));
    GuardedTailPage signed_input_page(Layout::values * sizeof(SignedQuantizedValue));
    GuardedTailPage packed_page(BlockBytes);
    GuardedTailPage unpacked_page(Layout::values * sizeof(RawPackedValue));
    ASSERT_TRUE(raw_input_page.valid());
    ASSERT_TRUE(signed_input_page.valid());
    ASSERT_TRUE(packed_page.valid());
    ASSERT_TRUE(unpacked_page.valid());
    ASSERT_GE(raw_input_page.page_bytes(), Layout::values * sizeof(RawPackedValue));
    ASSERT_GE(signed_input_page.page_bytes(), Layout::values * sizeof(SignedQuantizedValue));
    ASSERT_GE(packed_page.page_bytes(), BlockBytes);
    ASSERT_GE(unpacked_page.page_bytes(), Layout::values * sizeof(RawPackedValue));

    auto raw = raw_input_page.template ending_at_guard<RawPackedValue>(Layout::values);
    auto signed_values = signed_input_page.template ending_at_guard<SignedQuantizedValue>(Layout::values);
    for (std::size_t index = 0; index < Layout::values; ++index) {
        raw[index] = make_pattern(index + Bits * 17U + BlockBytes);
        signed_values[index] = std::bit_cast<SignedQuantizedValue>(raw[index]);
    }

    std::vector<u8> expected(BlockBytes);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    auto packed = packed_page.template ending_at_guard<u8>(BlockBytes);
    ASSERT_EQ(RawPacker::pack(raw, packed), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(packed.begin(), packed.end(), expected.begin()));

    auto signed_packed = packed_page.template ending_at_guard<u8>(BlockBytes);
    ASSERT_EQ(SignedPacker::pack(signed_values, signed_packed), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(signed_packed.begin(), signed_packed.end(), expected.begin()));

    auto unpacked = unpacked_page.template ending_at_guard<RawPackedValue>(Layout::values);
    ASSERT_EQ(Unpacker::unpack(std::span<const u8>(packed), unpacked), PERNIX_STATUS_OK);
    std::vector<RawPackedValue> expected_values(Layout::values);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, 1, expected_values));
    EXPECT_TRUE(std::equal(unpacked.begin(), unpacked.end(), expected_values.begin()));
}

template <std::size_t BlockBytes, std::size_t... WidthIndices>
void verify_vbmi_guard_page_widths(std::index_sequence<WidthIndices...>) {
    (verify_vbmi_guard_page_configuration<static_cast<unsigned>(WidthIndices + 1U), BlockBytes>(), ...);
}

template <std::size_t... BlockIndices>
void verify_vbmi_guard_page_matrix(std::index_sequence<BlockIndices...>) {
    constexpr std::array<std::size_t, 5> block_sizes{64, 128, 256, 512, 1024};
    (verify_vbmi_guard_page_widths<block_sizes[BlockIndices]>(std::make_index_sequence<32>{}), ...);
}
#endif

template <std::size_t... BlockIndices>
void verify_vbmi_matrix(std::index_sequence<BlockIndices...>) {
    constexpr std::array<std::size_t, 5> block_sizes{64, 128, 256, 512, 1024};
    (verify_vbmi_widths<block_sizes[BlockIndices]>(std::make_index_sequence<32>{}), ...);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT, typename NumericBackendTag = pernix::backend::Scalar>
void verify_vbmi_complete_pipeline() {
    using Layout             = pernix::detail::BlockLayout<Bits, BlockBytes>;
    using ScalarCompressor   = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::Scalar, pernix::ScalarQuantizationPolicy,
                                                        pernix::ScalarPackingPolicy, Bits, BlockBytes, FloatT>;
    using VbmiCompressor = pernix::StagedCompressor<NumericBackendTag, pernix::backend::AVX512VBMI,
                                                    pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                    Bits, BlockBytes, FloatT>;
    using ScalarDecompressor = pernix::StagedDecompressor<pernix::backend::Scalar, pernix::backend::Scalar, pernix::ScalarUnpackingPolicy,
                                                          pernix::ScalarDequantizationPolicy, Bits, BlockBytes, FloatT>;
    using VbmiDecompressor = pernix::StagedDecompressor<pernix::backend::AVX512VBMI, NumericBackendTag,
                                                        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                        Bits, BlockBytes, FloatT>;
    constexpr u32 blocks     = 3;
    constexpr std::size_t value_count = Layout::values * blocks;
    std::vector<FloatT> input(value_count);
    for (std::size_t index = 0; index < value_count; ++index) {
        const int centered = static_cast<int>((index * 37U + Bits * 11U) % 2049U) - 1024;
        input[index]       = static_cast<FloatT>(centered) / FloatT{32};
    }

    std::vector<u8> expected_packed(BlockBytes * blocks), packed(BlockBytes * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, Bits, BlockBytes, FloatT{4}, expected_packed));
    ASSERT_EQ(ScalarCompressor::compress_blocks(input, FloatT{4}, expected_packed, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(VbmiCompressor::compress_blocks(input, FloatT{4}, packed, blocks), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_packed);

    std::vector<FloatT> expected_values(value_count), actual_values(value_count);
    for (const bool signed_values : {true, false}) {
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected_packed, Bits, BlockBytes, blocks, FloatT{0.25}, signed_values,
                                                                  expected_values));
        ASSERT_EQ(ScalarDecompressor::decompress_blocks(expected_packed, FloatT{0.25}, expected_values, blocks, signed_values),
                  PERNIX_STATUS_OK);
        ASSERT_EQ(VbmiDecompressor::decompress_blocks(packed, FloatT{0.25}, actual_values, blocks, signed_values), PERNIX_STATUS_OK);
        EXPECT_EQ(actual_values, expected_values) << "signed=" << signed_values;
    }
}

template <std::size_t BlockBytes, typename FloatT, std::size_t... WidthIndices>
void verify_pipeline_widths(std::index_sequence<WidthIndices...>) {
    (verify_vbmi_complete_pipeline<static_cast<unsigned>(WidthIndices + 1U), BlockBytes, FloatT>(), ...);
}

template <typename FloatT>
void verify_pipeline_matrix() {
    verify_pipeline_widths<64, FloatT>(std::make_index_sequence<32>{});
    verify_pipeline_widths<128, FloatT>(std::make_index_sequence<32>{});
    verify_pipeline_widths<256, FloatT>(std::make_index_sequence<32>{});
    verify_pipeline_widths<512, FloatT>(std::make_index_sequence<32>{});
    verify_pipeline_widths<1024, FloatT>(std::make_index_sequence<32>{});
}

template <std::size_t BlockBytes, typename FloatT, typename NumericBackendTag>
void verify_vbmi_mixed_width_set() {
    verify_vbmi_complete_pipeline<1, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<8, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<12, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<16, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<24, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<25, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<31, BlockBytes, FloatT, NumericBackendTag>();
    verify_vbmi_complete_pipeline<32, BlockBytes, FloatT, NumericBackendTag>();
}

template <typename FloatT, typename NumericBackendTag>
void verify_vbmi_mixed_pipeline_matrix() {
    verify_vbmi_mixed_width_set<64, FloatT, NumericBackendTag>();
    verify_vbmi_mixed_width_set<128, FloatT, NumericBackendTag>();
    verify_vbmi_mixed_width_set<256, FloatT, NumericBackendTag>();
    verify_vbmi_mixed_width_set<512, FloatT, NumericBackendTag>();
    verify_vbmi_mixed_width_set<1024, FloatT, NumericBackendTag>();
}
}  // namespace

TEST(Avx512VbmiPackingTest, RegistryRequiresOnlyFbwAndVbmiForTheIndependentStage) {
    using namespace pernix::internal::dispatch_registry;
    const auto* descriptor = find_stage_backend(StageBackend::X86Avx512VBMI);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->capabilities.common.required_cpu_features, CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi);
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
    EXPECT_TRUE(descriptor->capabilities.common.compiled);
    EXPECT_EQ(descriptor->capabilities.operations, StagePacking | StageUnpacking);
    EXPECT_EQ(descriptor->capabilities.value_representations, StageSignedI32 | StageRawU32 | StagePackedBytes);
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 32, 1024, StageSignedI32, true, true));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StagePacking, 1, 64, StageRawU32));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageUnpacking, 1, 64, StagePackedBytes));
    EXPECT_TRUE(supports_stage_operation(*descriptor, StageUnpacking, 32, 1024, StagePackedBytes, true, true));
    pernix::internal::CpuFeatures f_bw_vbmi{};
    f_bw_vbmi.avx512f = true;
    f_bw_vbmi.avx512bw = true;
    f_bw_vbmi.avx512vbmi = true;
    EXPECT_TRUE(stage_runtime_supported(*descriptor, f_bw_vbmi));
    f_bw_vbmi.avx512bw = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, f_bw_vbmi));
    f_bw_vbmi.avx512bw = true;
    f_bw_vbmi.avx512vbmi = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, f_bw_vbmi));
    f_bw_vbmi.avx512vbmi = true;
    f_bw_vbmi.avx512f = false;
    EXPECT_FALSE(stage_runtime_supported(*descriptor, f_bw_vbmi));
#else
    EXPECT_FALSE(descriptor->capabilities.common.compiled);
    EXPECT_FALSE(supports_stage_operation(*descriptor, StagePacking, 12, 64, StageRawU32));
#endif
}

TEST(Avx512VbmiPackingTest, UncompiledStagesReturnUnsupportedImplementation) {
#if !defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
    std::array<RawPackedValue, 128> values{};
    std::array<u8, 64> packed{};
    EXPECT_EQ((pernix::Packer<pernix::backend::AVX512VBMI, 8, 64>::pack(values, packed)), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    std::array<RawPackedValue, 64> unpacked{};
    EXPECT_EQ((pernix::Unpacker<pernix::backend::AVX512VBMI, 8, 64>::unpack(packed, unpacked)), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
#endif
}

TEST(Avx512VbmiPackingTest, NativeUnavailableCallsRejectBeforeWriting) {
    if (pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "native AVX512VBMI is available";

    using RawPacker = pernix::Packer<pernix::backend::AVX512VBMI, 8, 64, RawPackedValue>;
    using Unpacker = pernix::Unpacker<pernix::backend::AVX512VBMI, 8, 64>;
    using Compressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::AVX512VBMI,
                                                pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, 8, 64, float>;
    using Decompressor = pernix::StagedDecompressor<pernix::backend::AVX512VBMI, pernix::backend::Scalar,
                                                    pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, 8, 64, float>;

    std::array<RawPackedValue, 64> raw_values{};
    std::array<u8, 64> packed{};
    packed.fill(0xa5U);
    EXPECT_EQ(RawPacker::pack(raw_values, packed), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](const u8 value) { return value == 0xa5U; }));

    std::array<RawPackedValue, 64> unpacked{};
    unpacked.fill(0xdeadbeefU);
    std::array<u8, 64> packed_input{};
    EXPECT_EQ(Unpacker::unpack(packed_input, unpacked), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(unpacked.begin(), unpacked.end(), [](const RawPackedValue value) { return value == 0xdeadbeefU; }));

    std::array<float, 64> float_input{};
    EXPECT_EQ(Compressor::compress(float_input, 1.0F, packed), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](const u8 value) { return value == 0xa5U; }));

    std::array<float, 64> float_output{};
    float_output.fill(-7.0F);
    EXPECT_EQ(Decompressor::decompress(packed_input, 1.0F, float_output, true), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(float_output.begin(), float_output.end(), [](const float value) { return value == -7.0F; }));
}

TEST(Avx512VbmiPackingTest, MatchesIndependentOracleForEveryWidthAndBlockSize) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "AVX512VBMI stage unavailable";
    verify_vbmi_matrix(std::make_index_sequence<5>{});
}

TEST(Avx512VbmiPackingTest, ExactLoadsAndStoresStopAtLinuxGuardPages) {
#if defined(__linux__)
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "AVX512VBMI stage unavailable";
    verify_vbmi_guard_page_matrix(std::make_index_sequence<5>{});
#else
    GTEST_SKIP() << "Linux guard pages unavailable";
#endif
}

TEST(Avx512VbmiPackingTest, CompleteAvx512VbmiPipelinesMatchScalarForTypesAndSignModes) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "AVX512VBMI stage unavailable";
    verify_pipeline_matrix<float>();
    verify_pipeline_matrix<double>();
}

TEST(Avx512VbmiPackingTest, Avx2NumericStagesComposeWithVbmiForEveryBlockSize) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>() ||
        !pernix::detail::backend_available<pernix::backend::AVX2>())
        GTEST_SKIP() << "AVX2/VBMI mixed pipeline unavailable";
    verify_vbmi_mixed_pipeline_matrix<float, pernix::backend::AVX2>();
    verify_vbmi_mixed_pipeline_matrix<double, pernix::backend::AVX2>();
}

TEST(Avx512VbmiPackingTest, Avx512FNumericStagesComposeWithVbmiForEveryBlockSize) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>() ||
        !pernix::detail::backend_available<pernix::backend::AVX512F>())
        GTEST_SKIP() << "AVX-512F/VBMI mixed pipeline unavailable";
    verify_vbmi_mixed_pipeline_matrix<float, pernix::backend::AVX512F>();
    verify_vbmi_mixed_pipeline_matrix<double, pernix::backend::AVX512F>();
}

TEST(Avx512VbmiPackingTest, OpenMpPackingAndUnpackingMatchSequentialExecution) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "AVX512VBMI stage unavailable";
    if (!pernix::execution::openmp_available())
        GTEST_SKIP() << "OpenMP production execution unavailable";

    constexpr unsigned bits           = 12;
    constexpr std::size_t block_bytes = 64;
    using Layout                      = pernix::detail::BlockLayout<bits, block_bytes>;
    using Packer                      = pernix::Packer<pernix::backend::AVX512VBMI, bits, block_bytes, SignedQuantizedValue>;
    using Unpacker                    = pernix::Unpacker<pernix::backend::AVX512VBMI, bits, block_bytes>;
    constexpr u32 blocks              = 3;
    constexpr std::size_t value_count = Layout::values * blocks;
    constexpr std::size_t byte_count  = block_bytes * blocks;
    std::vector<SignedQuantizedValue> signed_values(value_count);
    for (std::size_t index = 0; index < value_count; ++index)
        signed_values[index] = std::bit_cast<SignedQuantizedValue>(make_pattern(index));
    std::vector<u8> sequential(byte_count), parallel(byte_count);
    std::vector<RawPackedValue> sequential_values(value_count), parallel_values(value_count);
    ASSERT_EQ(Packer::pack_blocks(signed_values, sequential, blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(Unpacker::unpack_blocks(sequential, sequential_values, blocks), PERNIX_STATUS_OK);
    const auto policy = pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    ASSERT_EQ(Packer::pack_blocks(signed_values, parallel, blocks, policy), PERNIX_STATUS_OK);
    ASSERT_EQ(Unpacker::unpack_blocks(parallel, parallel_values, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(parallel, sequential);
    EXPECT_EQ(parallel_values, sequential_values);

    using Compressor = pernix::StagedCompressor<pernix::backend::Scalar, pernix::backend::AVX512VBMI,
                                                pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
                                                bits, block_bytes, float>;
    using Decompressor = pernix::StagedDecompressor<pernix::backend::AVX512VBMI, pernix::backend::Scalar,
                                                    pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
                                                    bits, block_bytes, float>;
    std::vector<float> float_input(value_count);
    for (std::size_t index = 0; index < value_count; ++index)
        float_input[index] = static_cast<float>(static_cast<int>(index % 127U) - 63) / 8.0F;
    std::vector<u8> pipeline_sequential(byte_count), pipeline_parallel(byte_count), pipeline_automatic(byte_count);
    std::vector<float> decoded_sequential(value_count), decoded_parallel(value_count), decoded_automatic(value_count);
    ASSERT_EQ(Compressor::compress_blocks(float_input, 16.0F, pipeline_sequential, blocks), PERNIX_STATUS_OK);
    pernix::execution::Report parallel_report{};
    ASSERT_EQ(Compressor::compress_blocks(float_input, 16.0F, pipeline_parallel, blocks, policy, &parallel_report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(pipeline_parallel, pipeline_sequential);
    EXPECT_EQ(parallel_report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
    EXPECT_GT(parallel_report.actual_threads, 1U);

    ASSERT_EQ(Decompressor::decompress_blocks(pipeline_sequential, 1.0F / 16.0F, decoded_sequential, blocks, true),
              PERNIX_STATUS_OK);
    ASSERT_EQ(Decompressor::decompress_blocks(pipeline_sequential, 1.0F / 16.0F, decoded_parallel, blocks, true, policy),
              PERNIX_STATUS_OK);
    EXPECT_EQ(decoded_parallel, decoded_sequential);

    const pernix::execution::OpenMP automatic{.threads = 4, .min_bytes_per_thread = 1U << 20U, .force_parallel = false};
    pernix::execution::Report automatic_report{};
    ASSERT_EQ(Compressor::compress_blocks(float_input, 16.0F, pipeline_automatic, blocks, automatic, &automatic_report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(pipeline_automatic, pipeline_sequential);
    EXPECT_EQ(automatic_report.effective, pernix::execution::EffectivePolicy::Sequential);
    EXPECT_EQ(automatic_report.fallback, pernix::execution::FallbackReason::Threshold);
    ASSERT_EQ(Decompressor::decompress_blocks(pipeline_sequential, 1.0F / 16.0F, decoded_automatic, blocks, true, automatic),
              PERNIX_STATUS_OK);
    EXPECT_EQ(decoded_automatic, decoded_sequential);
}

TEST(Avx512VbmiPackingTest, ConcurrentCallersUseIndependentBuffersRepeatedly) {
    if (!pernix::detail::backend_available<pernix::backend::AVX512VBMI>())
        GTEST_SKIP() << "AVX512VBMI stage unavailable";
    constexpr unsigned bits           = 17;
    constexpr std::size_t block_bytes = 128;
    using Layout                      = pernix::detail::BlockLayout<bits, block_bytes>;
    using Packer                      = pernix::Packer<pernix::backend::AVX512VBMI, bits, block_bytes, RawPackedValue>;
    using Unpacker                    = pernix::Unpacker<pernix::backend::AVX512VBMI, bits, block_bytes>;
    constexpr u32 blocks              = 5;
    constexpr std::size_t values      = Layout::values * blocks;
    constexpr std::size_t bytes       = block_bytes * blocks;
    constexpr std::size_t clients     = 4;
    std::array<bool, clients> passed{};
    std::array<std::thread, clients> workers;
    for (std::size_t client = 0; client < clients; ++client) {
        workers[client] = std::thread([&, client] {
            std::vector<RawPackedValue> input(values), expected_values(values), unpacked(values);
            std::vector<u8> expected(bytes), packed(bytes);
            for (std::size_t index = 0; index < values; ++index)
                input[index] = make_pattern(index + client * 7919U);
            if (!pernix::validation::pack_raw_values(input, bits, block_bytes, expected) ||
                !pernix::validation::unpack_raw_values(expected, bits, block_bytes, blocks, expected_values))
                return;
            for (unsigned repeat = 0; repeat < 20U; ++repeat) {
                if (Packer::pack_blocks(input, packed, blocks) != PERNIX_STATUS_OK || packed != expected ||
                    Unpacker::unpack_blocks(packed, unpacked, blocks) != PERNIX_STATUS_OK || unpacked != expected_values)
                    return;
            }
            passed[client] = true;
        });
    }
    for (auto& worker : workers)
        worker.join();
    EXPECT_TRUE(std::all_of(passed.begin(), passed.end(), [](const bool value) { return value; }));
}

TEST(Avx512VbmiPackingTest, InvalidSizesAndOverlappingBuffersAreRejectedBeforeWriting) {
    using Packer   = pernix::Packer<pernix::backend::AVX512VBMI, 8, 64, RawPackedValue>;
    using Unpacker = pernix::Unpacker<pernix::backend::AVX512VBMI, 8, 64>;
    std::array<RawPackedValue, 63> short_values{};
    std::array<u8, 64> packed{};
    packed.fill(0xa5U);
    EXPECT_EQ(Packer::pack(short_values, packed), PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](u8 value) { return value == 0xa5U; }));

    std::array<RawPackedValue, 64> aliased_values{};
    const std::span<const RawPackedValue> aliased_input(aliased_values);
    const std::span<u8> aliased_packed(reinterpret_cast<u8*>(aliased_values.data()), 64U);
    EXPECT_EQ(Packer::pack(aliased_input, aliased_packed), PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(Unpacker::unpack(aliased_packed, std::span<RawPackedValue>(aliased_values)), PERNIX_STATUS_INVALID_ARGUMENT);
}
