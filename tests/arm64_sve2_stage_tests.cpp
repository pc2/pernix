#include <pernix/detail/cpu_features.hpp>
#include <pernix/detail/implementation_registry.hpp>
#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <validation/oracle.hpp>

#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
#if defined(__linux__)
#include <linux/prctl.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif
#include <pernix/backend/sve2.hpp>
#endif

namespace {
using pernix::detail::RawPackedValue;
using pernix::detail::SignedQuantizedValue;
using pernix::internal::dispatch_registry::StageBackend;

constexpr std::array<std::size_t, 5> kBlockSizes{64, 128, 256, 512, 1024};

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

TEST(Arm64Sve2DispatchTest, UnsupportedSVE2OperationsAreRejectedWithoutWritingOutput) {
    if (pernix::detail::backend_implementation<pernix::backend::SVE2>::available())
        GTEST_SKIP() << "run this check with SVE2 disabled or on a CPU without baseline SVE2";
    EXPECT_FALSE(pernix::internal::dispatch_registry::stage_backend_available(StageBackend::Arm64Sve2));

    const auto* descriptor = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Sve2);
    ASSERT_NE(descriptor, nullptr);
    pernix::internal::CpuFeatures sve_only{};
    sve_only.sve = true;
    EXPECT_FALSE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only));
    sve_only.sve2 = true;
    EXPECT_TRUE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only) ==
                descriptor->capabilities.common.compiled);
    sve_only.sve = false;
    EXPECT_FALSE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only));

    std::array<u32, 16> raw{};
    std::array<u8, 64> packed{};
    packed.fill(0xa5U);
    EXPECT_EQ((pernix::Packer<pernix::backend::SVE2, 32, 64, u32>::pack(raw, packed)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](const u8 value) { return value == 0xa5U; }));

    std::array<u32, 16> unpacked{};
    unpacked.fill(0xdeadbeefU);
    EXPECT_EQ((pernix::Unpacker<pernix::backend::SVE2, 32, 64>::unpack(packed, unpacked)),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_TRUE(std::all_of(unpacked.begin(), unpacked.end(), [](const u32 value) { return value == 0xdeadbeefU; }));
}

#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
class Arm64Sve2StageTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!pernix::detail::backend_implementation<pernix::backend::SVE2>::available())
            GTEST_SKIP() << "baseline SVE2 is not available on the current CPU profile";
    }
};

template <unsigned Bits, std::size_t BlockBytes>
void verify_integer_configuration() {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    constexpr u32 kBlocks = 3;
    const std::size_t value_count = Layout::values * kBlocks;
    const std::size_t byte_count = BlockBytes * kBlocks;
    std::vector<u32> raw_storage(value_count + 2U, 0xdeadbeefU);
    std::vector<i32> signed_storage(value_count + 2U, static_cast<i32>(0x5a5a5a5aU));
    const std::span<u32> raw(raw_storage.data() + 1U, value_count);
    const std::span<i32> signed_values(signed_storage.data() + 1U, value_count);
    for (std::size_t index = 0; index < value_count; ++index) {
        raw[index] = make_raw_value(index);
        signed_values[index] = std::bit_cast<i32>(raw[index]);
    }

    std::vector<u8> expected(byte_count);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, expected));
    constexpr u8 kCanary = 0xa5U;
    std::vector<u8> packed_raw_storage(byte_count + 2U, kCanary);
    std::vector<u8> packed_signed_storage(byte_count + 2U, kCanary);
    const std::span<u8> packed_raw(packed_raw_storage.data() + 1U, byte_count);
    const std::span<u8> packed_signed(packed_signed_storage.data() + 1U, byte_count);
    ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, Bits, BlockBytes, u32>::pack_blocks(raw, packed_raw, kBlocks)),
              PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, Bits, BlockBytes, i32>::pack_blocks(signed_values, packed_signed, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(std::vector<u8>(packed_raw.begin(), packed_raw.end()), expected);
    EXPECT_EQ(std::vector<u8>(packed_signed.begin(), packed_signed.end()), expected);
    EXPECT_EQ(packed_raw_storage.front(), kCanary);
    EXPECT_EQ(packed_raw_storage.back(), kCanary);
    EXPECT_EQ(packed_signed_storage.front(), kCanary);
    EXPECT_EQ(packed_signed_storage.back(), kCanary);

    std::vector<u32> expected_raw(value_count);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, Bits, BlockBytes, kBlocks, expected_raw));
    std::vector<u8> unaligned_input(byte_count + 2U, kCanary);
    std::copy(packed_raw.begin(), packed_raw.end(), unaligned_input.begin() + 1);
    std::vector<u32> unpacked_storage(value_count + 2U, 0xabcdefabU);
    const std::span<const u8> packed_input(unaligned_input.data() + 1U, byte_count);
    const std::span<u32> unpacked(unpacked_storage.data() + 1U, value_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, Bits, BlockBytes>::unpack_blocks(packed_input, unpacked, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(std::vector<u32>(unpacked.begin(), unpacked.end()), expected_raw);
    EXPECT_EQ(unpacked_storage.front(), 0xabcdefabU);
    EXPECT_EQ(unpacked_storage.back(), 0xabcdefabU);
    EXPECT_EQ(unaligned_input.front(), kCanary);
    EXPECT_EQ(unaligned_input.back(), kCanary);

    std::vector<u8> scalar_packed(byte_count);
    ASSERT_EQ((pernix::Packer<pernix::backend::Scalar, Bits, BlockBytes, u32>::pack_blocks(raw, scalar_packed, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_packed, expected);
    std::vector<u32> scalar_unpacked(value_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::Scalar, Bits, BlockBytes>::unpack_blocks(packed_raw, scalar_unpacked, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(scalar_unpacked, expected_raw);
    std::vector<u32> cross_backend_unpacked(value_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, Bits, BlockBytes>::unpack_blocks(scalar_packed, cross_backend_unpacked,
                                                                                        kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(cross_backend_unpacked, expected_raw);

#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
    if (pernix::detail::backend_implementation<pernix::backend::NEON>::available()) {
        std::vector<u8> neon_packed(byte_count);
        ASSERT_EQ((pernix::Packer<pernix::backend::NEON, Bits, BlockBytes, u32>::pack_blocks(raw, neon_packed, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(neon_packed, expected);
        std::vector<u32> neon_unpacked(value_count);
        ASSERT_EQ((pernix::Unpacker<pernix::backend::NEON, Bits, BlockBytes>::unpack_blocks(packed_raw, neon_unpacked, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(neon_unpacked, expected_raw);
        ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, Bits, BlockBytes>::unpack_blocks(neon_packed,
                                                                                           cross_backend_unpacked, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(cross_backend_unpacked, expected_raw);
    }
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
    if (pernix::detail::backend_implementation<pernix::backend::SVE>::available()) {
        std::vector<u8> sve_packed(byte_count);
        ASSERT_EQ((pernix::Packer<pernix::backend::SVE, Bits, BlockBytes, u32>::pack_blocks(raw, sve_packed, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(sve_packed, expected);
        std::vector<u32> sve_unpacked(value_count);
        ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE, Bits, BlockBytes>::unpack_blocks(packed_raw, sve_unpacked, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(sve_unpacked, expected_raw);
        ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, Bits, BlockBytes>::unpack_blocks(sve_packed,
                                                                                           cross_backend_unpacked, kBlocks)),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(cross_backend_unpacked, expected_raw);
    }
#endif
}

template <std::size_t BlockBytes, std::size_t... Indices>
void verify_integer_widths(std::index_sequence<Indices...>) {
    (verify_integer_configuration<static_cast<unsigned>(Indices + 1U), BlockBytes>(), ...);
}

struct Sve2InteropState {
    bool write_reference;
    std::span<const u8> reference;
    std::vector<u8> written;
    std::size_t reference_offset = 0;
    u64 hash = 14695981039346656037ULL;
};

template <unsigned Bits, std::size_t BlockBytes>
void verify_interop_configuration(Sve2InteropState& state) {
    using Layout = pernix::detail::BlockLayout<Bits, BlockBytes>;
    constexpr u32 kBlocks = 3;
    const std::size_t value_count = Layout::values * kBlocks;
    const std::size_t byte_count = BlockBytes * kBlocks;
    std::vector<u32> raw(value_count);
    std::vector<i32> signed_values(value_count);
    for (std::size_t index = 0; index < value_count; ++index) {
        raw[index] = make_raw_value(index);
        signed_values[index] = std::bit_cast<i32>(raw[index]);
    }
    std::vector<u8> packed(byte_count);
    std::vector<u8> packed_signed(byte_count);
    std::vector<u8> oracle_bytes(byte_count);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, Bits, BlockBytes, oracle_bytes));
    ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, Bits, BlockBytes, u32>::pack_blocks(raw, packed, kBlocks)), PERNIX_STATUS_OK);
    ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, Bits, BlockBytes, i32>::pack_blocks(signed_values, packed_signed, kBlocks)),
              PERNIX_STATUS_OK);
    EXPECT_EQ(packed, oracle_bytes);
    EXPECT_EQ(packed_signed, oracle_bytes);

    std::span<const u8> source = packed;
    if (state.write_reference) {
        state.written.insert(state.written.end(), packed.begin(), packed.end());
    } else {
        ASSERT_LE(state.reference_offset + byte_count, state.reference.size());
        source = state.reference.subspan(state.reference_offset, byte_count);
        EXPECT_TRUE(std::equal(source.begin(), source.end(), packed.begin()));
    }

    std::vector<u32> decoded(value_count);
    std::vector<u32> expected(value_count);
    ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, Bits, BlockBytes>::unpack_blocks(source, decoded, kBlocks)), PERNIX_STATUS_OK);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(source, Bits, BlockBytes, kBlocks, expected));
    EXPECT_EQ(decoded, expected);
    for (const u8 byte : packed) {
        state.hash ^= byte;
        state.hash *= 1099511628211ULL;
    }
    if (!state.write_reference) state.reference_offset += byte_count;
}

template <std::size_t BlockBytes, std::size_t... Indices>
void verify_interop_widths(Sve2InteropState& state, std::index_sequence<Indices...>) {
    (verify_interop_configuration<static_cast<unsigned>(Indices + 1U), BlockBytes>(state), ...);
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
        std::vector<FloatT> decoded(Layout::values), expected(Layout::values);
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

TEST_F(Arm64Sve2StageTest, RegistryAdvertisesOnlyIndependentIntegerStages) {
    const auto* descriptor = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Sve2);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_TRUE(descriptor->capabilities.common.compiled);
    EXPECT_EQ(descriptor->capabilities.common.required_cpu_features,
              static_cast<u32>(pernix::internal::dispatch_registry::CpuSve | pernix::internal::dispatch_registry::CpuSve2));
    EXPECT_EQ(descriptor->capabilities.operations,
              static_cast<u8>(pernix::internal::dispatch_registry::StagePacking | pernix::internal::dispatch_registry::StageUnpacking));
    EXPECT_TRUE(pernix::detail::backend_implementation<pernix::backend::SVE2>::available());
    pernix::internal::CpuFeatures sve_only{};
    sve_only.sve = true;
    EXPECT_FALSE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only));
    sve_only.sve2 = true;
    EXPECT_TRUE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only));
    sve_only.sve = false;
    EXPECT_FALSE(pernix::internal::dispatch_registry::stage_runtime_supported(*descriptor, sve_only));
    for (unsigned bits = 1; bits <= 32; ++bits) {
        for (const auto block_bytes : kBlockSizes) {
            EXPECT_TRUE(pernix::internal::dispatch_registry::supports_stage_operation(
                *descriptor, pernix::internal::dispatch_registry::StagePacking, static_cast<u8>(bits),
                static_cast<u32>(block_bytes), pernix::internal::dispatch_registry::StageSignedI32 |
                                                   pernix::internal::dispatch_registry::StagePackedBytes, true, true));
            EXPECT_TRUE(pernix::internal::dispatch_registry::supports_stage_operation(
                *descriptor, pernix::internal::dispatch_registry::StageUnpacking, static_cast<u8>(bits),
                static_cast<u32>(block_bytes), pernix::internal::dispatch_registry::StageRawU32 |
                                                   pernix::internal::dispatch_registry::StagePackedBytes, true, true));
            EXPECT_FALSE(pernix::internal::dispatch_registry::supports_stage_operation(
                *descriptor, pernix::internal::dispatch_registry::StageQuantization, static_cast<u8>(bits),
                static_cast<u32>(block_bytes), pernix::internal::dispatch_registry::StageFloat32 |
                                                   pernix::internal::dispatch_registry::StageSignedI32));
        }
    }
}

TEST_F(Arm64Sve2StageTest, ReportsExecutingThreadsVectorLengthAndLinuxCapabilities) {
    const std::size_t bytes = pernix::internal::sve2_stage::current_vector_bytes();
    EXPECT_GE(bytes, 16U);
    EXPECT_LE(bytes, 256U);
    EXPECT_EQ(bytes % 16U, 0U);
    std::cout << "SVE2_ACTUAL_VL_BYTES=" << bytes << '\n';
    std::cout << "SVE2_BACKEND_EXECUTED=arm64-sve2\n";
#if defined(__linux__)
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    EXPECT_NE((hwcap & HWCAP_SVE), 0UL);
    EXPECT_NE((hwcap2 & HWCAP2_SVE2), 0UL);
    std::cout << "SVE2_HWCAP=" << hwcap << '\n';
    std::cout << "SVE2_HWCAP2=" << hwcap2 << '\n';
#endif
}

TEST_F(Arm64Sve2StageTest, PackingAndUnpackingMatchOracleAndOtherBackendsForAllWidthsAndBlocks) {
    verify_integer_widths<64>(std::make_index_sequence<32>{});
    verify_integer_widths<128>(std::make_index_sequence<32>{});
    verify_integer_widths<256>(std::make_index_sequence<32>{});
    verify_integer_widths<512>(std::make_index_sequence<32>{});
    verify_integer_widths<1024>(std::make_index_sequence<32>{});
}

TEST_F(Arm64Sve2StageTest, MixedScalarAndVectorPipelinesMatchOracleAcrossWidthsAndBlocks) {
    verify_pipeline_matrix<float, pernix::backend::Scalar, pernix::backend::SVE2>();
    verify_pipeline_matrix<double, pernix::backend::Scalar, pernix::backend::SVE2>();
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
    if (pernix::detail::backend_implementation<pernix::backend::SVE>::available()) {
        verify_pipeline_matrix<float, pernix::backend::SVE, pernix::backend::SVE2>();
        verify_pipeline_matrix<double, pernix::backend::SVE, pernix::backend::SVE2>();
    }
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
    if (pernix::detail::backend_implementation<pernix::backend::NEON>::available()) {
        verify_pipeline_matrix<float, pernix::backend::NEON, pernix::backend::SVE2>();
        verify_pipeline_matrix<double, pernix::backend::NEON, pernix::backend::SVE2>();
    }
#endif
}

TEST_F(Arm64Sve2StageTest, CrossVectorLengthArtifactsMatchAndDecode) {
    const char* const path = std::getenv("PERNIX_SVE2_INTEROP_FILE");
    const char* const mode = std::getenv("PERNIX_SVE2_INTEROP_MODE");
    if (path == nullptr || mode == nullptr)
        GTEST_SKIP() << "set PERNIX_SVE2_INTEROP_FILE and PERNIX_SVE2_INTEROP_MODE to run cross-process validation";
    const bool write_reference = std::string(mode) == "write";
    ASSERT_TRUE(write_reference || std::string(mode) == "read") << "mode must be write or read";

    std::vector<u8> reference;
    if (!write_reference) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(input) << "cannot open reference artifact " << path;
        const auto end = input.tellg();
        ASSERT_GE(end, std::streampos{0});
        reference.resize(static_cast<std::size_t>(end));
        input.seekg(0);
        input.read(reinterpret_cast<char*>(reference.data()), static_cast<std::streamsize>(reference.size()));
        ASSERT_TRUE(input.good() || input.eof()) << "cannot read reference artifact " << path;
    }

    Sve2InteropState state{write_reference, reference, {}, 0U, 14695981039346656037ULL};
    verify_interop_widths<64>(state, std::make_index_sequence<32>{});
    verify_interop_widths<128>(state, std::make_index_sequence<32>{});
    verify_interop_widths<256>(state, std::make_index_sequence<32>{});
    verify_interop_widths<512>(state, std::make_index_sequence<32>{});
    verify_interop_widths<1024>(state, std::make_index_sequence<32>{});
    if (write_reference) {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(output) << "cannot create reference artifact " << path;
        output.write(reinterpret_cast<const char*>(state.written.data()), static_cast<std::streamsize>(state.written.size()));
        ASSERT_TRUE(output) << "cannot write reference artifact " << path;
    } else {
        EXPECT_EQ(state.reference_offset, reference.size());
    }
    std::cout << "SVE2_INTEROP_HASH=" << state.hash << '\n';
}

TEST_F(Arm64Sve2StageTest, OpenMpPackingAndUnpackingMatchSequentialResults) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "AArch64 OpenMP runtime is unavailable";
    constexpr unsigned kBits = 17;
    constexpr std::size_t kBlockBytes = 64;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    constexpr u32 kBlocks = 7;
    std::vector<u32> raw(Layout::values * kBlocks);
    for (std::size_t index = 0; index < raw.size(); ++index) raw[index] = make_raw_value(index);

    auto verify_configuration = [&](const u32 blocks, const pernix::execution::OpenMP policy,
                                    const pernix::execution::FallbackReason expected_fallback) {
        const auto value_count = static_cast<std::size_t>(blocks) * Layout::values;
        const auto byte_count = static_cast<std::size_t>(blocks) * kBlockBytes;
        const std::span<const u32> source(raw.data(), value_count);
        std::vector<u8> expected(byte_count);
        std::vector<u8> packed(byte_count, 0xc3U);
        std::vector<u32> expected_raw(value_count);
        std::vector<u32> decoded(value_count, 0xdeadbeefU);
        ASSERT_TRUE(pernix::validation::pack_raw_values(source, kBits, kBlockBytes, expected));
        ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, kBits, kBlockBytes, blocks, expected_raw));

        pernix::execution::Report pack_report;
        ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, u32>::pack_blocks(
                      source, packed, blocks, policy, &pack_report)), PERNIX_STATUS_OK);
        EXPECT_EQ(packed, expected);
        EXPECT_EQ(pack_report.requested_threads, policy.threads);
        EXPECT_EQ(pack_report.fallback, expected_fallback);
        const unsigned expected_threads = expected_fallback == pernix::execution::FallbackReason::None
                                              ? std::min(policy.threads, blocks)
                                              : 1U;
        EXPECT_EQ(pack_report.actual_threads, expected_threads);

        pernix::execution::Report unpack_report;
        ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, kBits, kBlockBytes>::unpack_blocks(
                      packed, decoded, blocks, policy, &unpack_report)), PERNIX_STATUS_OK);
        EXPECT_EQ(decoded, expected_raw);
        EXPECT_EQ(unpack_report.requested_threads, policy.threads);
        EXPECT_EQ(unpack_report.fallback, expected_fallback);
        EXPECT_EQ(unpack_report.actual_threads, expected_threads);

        const auto expected_effective = expected_fallback == pernix::execution::FallbackReason::None
                                            ? pernix::execution::EffectivePolicy::OpenMPExecution
                                            : pernix::execution::EffectivePolicy::Sequential;
        EXPECT_EQ(pack_report.effective, expected_effective);
        EXPECT_EQ(unpack_report.effective, expected_effective);
    };

    // Forced execution with one, two, and four requested workers over a
    // nondivisible seven-block range exercises the production batch executor.
    for (const unsigned workers : {1U, 2U, 4U}) {
        verify_configuration(kBlocks,
                             pernix::execution::OpenMP{.threads = workers, .min_bytes_per_thread = 0, .force_parallel = true},
                             pernix::execution::FallbackReason::None);
    }

    // With only two work units, the executor must cap a four-worker request
    // to the available block count while preserving exact output.
    verify_configuration(2U,
                         pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true},
                         pernix::execution::FallbackReason::None);

    // The normal threshold policy falls back on a small SVE2 batch and reports
    // that it executed sequentially.
    verify_configuration(kBlocks,
                         pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 1024, .force_parallel = false},
                         pernix::execution::FallbackReason::Threshold);

    // Concurrent callers use independent inputs and output storage while each
    // invokes the production OpenMP pack and unpack APIs.
    constexpr unsigned kClients = 4;
    std::array<std::vector<u32>, kClients> concurrent_raw;
    std::array<std::vector<u8>, kClients> concurrent_expected;
    std::array<std::vector<u32>, kClients> concurrent_expected_raw;
    std::array<std::vector<u8>, kClients> concurrent_packed;
    std::array<std::vector<u32>, kClients> concurrent_decoded;
    std::array<pernix::execution::Report, kClients> concurrent_pack_reports{};
    std::array<pernix::execution::Report, kClients> concurrent_unpack_reports{};
    std::array<pernix_status, kClients> pack_status{};
    std::array<pernix_status, kClients> unpack_status{};
    std::array<std::thread, kClients> clients;
    for (unsigned client = 0; client < kClients; ++client) {
        concurrent_raw[client].resize(raw.size());
        for (std::size_t index = 0; index < raw.size(); ++index)
            concurrent_raw[client][index] = make_raw_value(index + client * 19U);
        concurrent_expected[client].resize(kBlockBytes * kBlocks);
        concurrent_expected_raw[client].resize(raw.size());
        concurrent_packed[client].resize(kBlockBytes * kBlocks, 0x5aU);
        concurrent_decoded[client].resize(raw.size(), 0xabcdefabU);
        ASSERT_TRUE(pernix::validation::pack_raw_values(concurrent_raw[client], kBits, kBlockBytes,
                                                        concurrent_expected[client]));
        ASSERT_TRUE(pernix::validation::unpack_raw_values(concurrent_expected[client], kBits, kBlockBytes,
                                                          kBlocks, concurrent_expected_raw[client]));
    }
    for (unsigned client = 0; client < kClients; ++client) {
        clients[client] = std::thread([&, client] {
            const pernix::execution::OpenMP policy{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
            pack_status[client] = pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, u32>::pack_blocks(
                concurrent_raw[client], concurrent_packed[client], kBlocks, policy, &concurrent_pack_reports[client]);
            if (pack_status[client] == PERNIX_STATUS_OK)
                unpack_status[client] = pernix::Unpacker<pernix::backend::SVE2, kBits, kBlockBytes>::unpack_blocks(
                    concurrent_packed[client], concurrent_decoded[client], kBlocks, policy,
                    &concurrent_unpack_reports[client]);
        });
    }
    for (auto& client : clients) client.join();
    for (unsigned client = 0; client < kClients; ++client) {
        EXPECT_EQ(pack_status[client], PERNIX_STATUS_OK);
        EXPECT_EQ(unpack_status[client], PERNIX_STATUS_OK);
        EXPECT_EQ(concurrent_packed[client], concurrent_expected[client]);
        EXPECT_EQ(concurrent_decoded[client], concurrent_expected_raw[client]);
        EXPECT_EQ(concurrent_pack_reports[client].effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_EQ(concurrent_unpack_reports[client].effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        EXPECT_EQ(concurrent_pack_reports[client].requested_threads, 2U);
        EXPECT_EQ(concurrent_unpack_reports[client].requested_threads, 2U);
        EXPECT_EQ(concurrent_pack_reports[client].actual_threads, 2U);
        EXPECT_EQ(concurrent_unpack_reports[client].actual_threads, 2U);
    }
}

#if defined(__linux__) && defined(PR_SVE_SET_VL) && defined(PR_SVE_VL_LEN_MASK)
TEST_F(Arm64Sve2StageTest, WorkerThreadsUseTheirOwnVectorLengths) {
    constexpr unsigned kBits = 13;
    constexpr std::size_t kBlockBytes = 64;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    constexpr std::array<unsigned long, 2> kRequestedBytes{16UL, 48UL};
    std::array<std::array<u32, Layout::values>, 2> raw{};
    std::array<std::array<u8, kBlockBytes>, 2> packed{};
    std::array<std::array<u32, Layout::values>, 2> decoded{};
    std::array<std::array<u8, kBlockBytes>, 2> expected_bytes{};
    std::array<std::array<u32, Layout::values>, 2> expected_values{};
    std::array<int, 2> configured{-1, -1};
    std::array<std::size_t, 2> actual{};
    std::array<pernix_status, 2> pack_status{PERNIX_STATUS_INVALID_ARGUMENT, PERNIX_STATUS_INVALID_ARGUMENT};
    std::array<pernix_status, 2> unpack_status{PERNIX_STATUS_INVALID_ARGUMENT, PERNIX_STATUS_INVALID_ARGUMENT};
    std::array<std::thread, 2> workers;

    for (std::size_t worker = 0; worker < raw.size(); ++worker) {
        for (std::size_t index = 0; index < raw[worker].size(); ++index)
            raw[worker][index] = make_raw_value(index + worker * 17U);
        ASSERT_TRUE(pernix::validation::pack_raw_values(raw[worker], kBits, kBlockBytes, expected_bytes[worker]));
        ASSERT_TRUE(pernix::validation::unpack_raw_values(expected_bytes[worker], kBits, kBlockBytes, 1, expected_values[worker]));
        workers[worker] = std::thread([&, worker] {
            configured[worker] = ::prctl(PR_SVE_SET_VL, kRequestedBytes[worker], 0UL, 0UL, 0UL);
            if (configured[worker] < 0) return;
            actual[worker] = pernix::internal::sve2_stage::current_vector_bytes();
            pack_status[worker] = pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, u32>::pack(
                raw[worker], packed[worker]);
            if (pack_status[worker] == PERNIX_STATUS_OK)
                unpack_status[worker] = pernix::Unpacker<pernix::backend::SVE2, kBits, kBlockBytes>::unpack(
                    packed[worker], decoded[worker]);
        });
    }
    for (auto& worker : workers) worker.join();
    if (configured[0] < 0 || configured[1] < 0)
        GTEST_SKIP() << "Linux/QEMU does not support PR_SVE_SET_VL for independent worker threads";
    const std::size_t returned0 = static_cast<std::size_t>(configured[0] & PR_SVE_VL_LEN_MASK);
    const std::size_t returned1 = static_cast<std::size_t>(configured[1] & PR_SVE_VL_LEN_MASK);
    if (returned0 == returned1 || actual[0] == actual[1])
        GTEST_SKIP() << "the current CPU profile does not expose two worker vector lengths";
    EXPECT_EQ(actual[0], returned0);
    EXPECT_EQ(actual[1], returned1);
    for (std::size_t worker = 0; worker < raw.size(); ++worker) {
        EXPECT_EQ(pack_status[worker], PERNIX_STATUS_OK);
        EXPECT_EQ(unpack_status[worker], PERNIX_STATUS_OK);
        EXPECT_EQ(packed[worker], expected_bytes[worker]);
        EXPECT_EQ(decoded[worker], expected_values[worker]);
    }
    std::cout << "SVE2_WORKER_VL_BYTES=" << actual[0] << ',' << actual[1] << '\n';
}
#endif

#if defined(__linux__)
TEST_F(Arm64Sve2StageTest, ExactTailLoadsAndStoresStopAtGuardPages) {
    constexpr unsigned kBits = 17;
    constexpr std::size_t kBlockBytes = 64;
    using Layout = pernix::detail::BlockLayout<kBits, kBlockBytes>;
    GuardedRegion input_values(Layout::values * sizeof(u32));
    GuardedRegion packed_bytes(kBlockBytes);
    GuardedRegion packed_input(kBlockBytes);
    GuardedRegion output_values(Layout::values * sizeof(u32));
    ASSERT_TRUE(input_values.valid());
    ASSERT_TRUE(packed_bytes.valid());
    ASSERT_TRUE(packed_input.valid());
    ASSERT_TRUE(output_values.valid());
    auto raw = input_values.end_span<u32>(Layout::values);
    auto output = packed_bytes.end_span<u8>(kBlockBytes);
    auto source = packed_input.end_span<u8>(kBlockBytes);
    auto decoded = output_values.end_span<u32>(Layout::values);
    for (std::size_t index = 0; index < raw.size(); ++index) raw[index] = make_raw_value(index);
    std::vector<u8> expected(kBlockBytes);
    ASSERT_TRUE(pernix::validation::pack_raw_values(raw, kBits, kBlockBytes, expected));
    ASSERT_EQ((pernix::Packer<pernix::backend::SVE2, kBits, kBlockBytes, u32>::pack(raw, output)), PERNIX_STATUS_OK);
    EXPECT_EQ(std::vector<u8>(output.begin(), output.end()), expected);
    std::copy(expected.begin(), expected.end(), source.begin());
    ASSERT_EQ((pernix::Unpacker<pernix::backend::SVE2, kBits, kBlockBytes>::unpack(source, decoded)), PERNIX_STATUS_OK);
    std::vector<u32> expected_values(Layout::values);
    ASSERT_TRUE(pernix::validation::unpack_raw_values(expected, kBits, kBlockBytes, 1, expected_values));
    EXPECT_EQ(std::vector<u32>(decoded.begin(), decoded.end()), expected_values);
}
#endif
#else
TEST(Arm64Sve2StageTest, NotBuiltOnThisTarget) {
    GTEST_SKIP() << "independent ARM64 SVE2 stages are not part of this target";
}
#endif
}  // namespace
