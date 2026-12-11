#include <pernix/pernix.hpp>
#include <validation/oracle.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
template<unsigned Bits, unsigned Bytes, typename FloatT>
void parallel_case() {
    constexpr std::size_t per_block = Bytes * 8 / Bits;
    constexpr u32 blocks = 3;
    using Scalar = pernix::backend::Scalar;
    using Pipeline = pernix::Pipeline<Scalar, Bits, Bytes, FloatT>;
    using Quant = pernix::Quantizer<Scalar, Bits, FloatT>;
    using Dequant = pernix::Dequantizer<Scalar, Bits, FloatT>;
    using Pack = pernix::Packer<Scalar, Bits, Bytes, i32>;
    using RawPack = pernix::Packer<Scalar, Bits, Bytes, u32>;
    using Unpack = pernix::Unpacker<Scalar, Bits, Bytes>;
    const pernix::execution::OpenMP policy{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    SCOPED_TRACE(::testing::Message() << "bits=" << Bits << " block=" << Bytes << " float=" << sizeof(FloatT));
    std::vector<FloatT> input(per_block * blocks), restored(input.size()), oracle_output(input.size());
    std::vector<i32> codes(input.size());
    std::vector<u32> raw(input.size());
    std::vector<u8> output(Bytes * blocks), expected(output.size());
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<FloatT>(static_cast<int>(i % 31) - 15) / FloatT{8};
    ASSERT_TRUE(pernix::validation::compress_oracle<FloatT>(input, Bits, Bytes, FloatT{4}, expected));
    ASSERT_EQ(Quant::quantize(input, FloatT{4}, codes, policy), PERNIX_STATUS_OK);
    for (std::size_t i = 0; i < input.size(); ++i)
        EXPECT_EQ(codes[i], pernix::validation::quantize_oracle(input[i], FloatT{4}, Bits));
    ASSERT_EQ(Pack::pack_blocks(codes, output, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected);
    ASSERT_EQ(Unpack::unpack_blocks(expected, raw, blocks, policy), PERNIX_STATUS_OK);
    for (std::size_t i = 0; i < raw.size(); ++i)
        EXPECT_EQ(raw[i], static_cast<u32>(codes[i]) & pernix::validation::raw_value_mask(Bits));
    ASSERT_EQ(RawPack::pack_blocks(raw, output, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected);
    ASSERT_EQ((Dequant::template dequantize<i32>(codes, FloatT{0.25}, restored, policy)), PERNIX_STATUS_OK);
    for (std::size_t i = 0; i < input.size(); ++i) EXPECT_EQ(restored[i], static_cast<FloatT>(codes[i]) * FloatT{0.25});
    ASSERT_EQ((Dequant::template dequantize<u32>(raw, FloatT{0.25}, restored, policy)), PERNIX_STATUS_OK);
    for (std::size_t i = 0; i < input.size(); ++i) EXPECT_EQ(restored[i], static_cast<FloatT>(raw[i]) * FloatT{0.25});
    ASSERT_EQ(Pipeline::FusedCompressor::compress_blocks(input, FloatT{4}, output, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected);
    ASSERT_EQ(Pipeline::StagedCompressor::compress_blocks(input, FloatT{4}, output, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected);
    for (const bool sign : {false, true}) {
        ASSERT_TRUE(pernix::validation::dequantize_oracle<FloatT>(expected, Bits, Bytes, blocks, FloatT{0.25}, sign, oracle_output));
        ASSERT_EQ(Pipeline::FusedDecompressor::decompress_blocks(expected, FloatT{0.25}, restored, blocks, sign, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(restored, oracle_output);
        ASSERT_EQ(Pipeline::StagedDecompressor::decompress_blocks(expected, FloatT{0.25}, restored, blocks, sign, policy), PERNIX_STATUS_OK);
        EXPECT_EQ(restored, oracle_output);
    }
}
template<unsigned Bits, typename FloatT> void layouts() {
    parallel_case<Bits,64,FloatT>(); parallel_case<Bits,128,FloatT>(); parallel_case<Bits,256,FloatT>();
    parallel_case<Bits,512,FloatT>(); parallel_case<Bits,1024,FloatT>();
}
template<typename FloatT, std::size_t... I> void widths(std::index_sequence<I...>) { (layouts<I+1,FloatT>(), ...); }
}  // namespace

TEST(ExecutionCodecTest, AllScalarOperationsMatchOracleAcrossLayoutsF32) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    widths<float>(std::make_index_sequence<32>{});
}
TEST(ExecutionCodecTest, AllScalarOperationsMatchOracleAcrossLayoutsF64) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    widths<double>(std::make_index_sequence<32>{});
}

namespace {
template<unsigned Bits, typename FloatT> void rounding_case(int mode) {
    constexpr std::size_t n = 521;
    std::vector<FloatT> input(n), sequential(n), parallel(n);
    std::vector<i32> expected(n), actual(n);
    for (std::size_t i = 0; i < n; ++i)
        input[i] = static_cast<FloatT>(static_cast<int>(i % 31) - 15) + FloatT{0.5};
    const auto policy = pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    using Quant = pernix::Quantizer<pernix::backend::Scalar, Bits, FloatT>;
    using Dequant = pernix::Dequantizer<pernix::backend::Scalar, Bits, FloatT>;
    ASSERT_EQ(Quant::quantize(input, FloatT{1}, expected), PERNIX_STATUS_OK);
    ASSERT_EQ(Quant::quantize(input, FloatT{1}, actual, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(actual, expected) << "width=" << Bits << " mode=" << mode;
    for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(actual[i], pernix::validation::quantize_oracle(input[i], FloatT{1}, Bits));
    ASSERT_EQ((Dequant::template dequantize<i32>(expected, FloatT{0.1}, sequential)), PERNIX_STATUS_OK);
    ASSERT_EQ((Dequant::template dequantize<i32>(expected, FloatT{0.1}, parallel, policy)), PERNIX_STATUS_OK);
    EXPECT_EQ(parallel, sequential);
    EXPECT_EQ(std::fegetround(), mode);
}
}
TEST(ExecutionCodecTest, ReusedWorkersPreserveQuantizationAndDequantizationRoundingModes) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    const int initial = std::fegetround();
    ASSERT_NE(initial, -1);
    struct Restore { int mode; ~Restore() { std::fesetround(mode); } } restore{initial};
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO, FE_TONEAREST}) {
        ASSERT_EQ(std::fesetround(mode), 0);
        rounding_case<25, float>(mode); rounding_case<31, float>(mode); rounding_case<32, float>(mode);
        rounding_case<25, double>(mode); rounding_case<31, double>(mode); rounding_case<32, double>(mode);
    }
}

TEST(ExecutionCodecTest, RuntimeDispatchRunsSafeSimdAndRejectsUnsafeAvx2) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    const auto policy = pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    constexpr u8 bits = 12;
    constexpr u32 block_bytes = 64, blocks = 7;
    constexpr std::size_t per_block = (block_bytes * 8) / bits;
    std::vector<float> input(per_block * blocks), restored(input.size()), oracle_output(input.size());
    std::vector<u8> output(block_bytes * blocks), expected(output.size());
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 8.0F;
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, bits, block_bytes, 4.0F, expected));
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected, bits, block_bytes, blocks, 0.25F, true, oracle_output));
    for (const auto backend : {pernix::Backend::Fallback, pernix::Backend::X86Avx2, pernix::Backend::X86Bmi2}) {
        pernix::Dispatcher dispatcher;
        if (pernix::Dispatcher::create(backend, dispatcher) != PERNIX_STATUS_OK) continue;
        SCOPED_TRACE(static_cast<int>(backend));
        pernix::execution::Report report;
        const auto status = dispatcher.compress_blocks<float>(bits, block_bytes, input, 4.0F, output, blocks, policy, &report);
        if (status == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) continue;
        ASSERT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(output, expected);
        EXPECT_EQ(report.effective, pernix::execution::EffectivePolicy::OpenMPExecution);
        ASSERT_EQ(dispatcher.decompress_blocks<float>(bits, block_bytes, expected, 0.25F, restored, blocks, true, policy, &report),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(restored, oracle_output);
    }
    pernix::Dispatcher avx2;
    if (pernix::Dispatcher::create(pernix::Backend::X86Avx2, avx2) == PERNIX_STATUS_OK) {
        std::vector<float> values(512);
        std::vector<u8> guarded(64, 0xa5);
        EXPECT_EQ(avx2.compress_blocks<float>(1, 64, values, 1.0F, guarded, 1, policy), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_TRUE(std::all_of(guarded.begin(), guarded.end(), [](u8 value) { return value == 0xa5; }));
    }
}

TEST(ExecutionCodecTest, ValidatesWholeWorkloadAndPreservesUnalignedCanaries) {
    using Scalar = pernix::backend::Scalar;
    using Codec = pernix::Pipeline<Scalar, 25, 64, float>;
    constexpr u32 blocks = 79;
    constexpr std::size_t per_block = (64 * 8) / 25;
    const auto policy = pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    std::vector<float> input(per_block * blocks, 0.25F), restored(input.size());
    std::vector<u8> storage(64 * blocks + 2, 0xa5), expected(64 * blocks);
    const std::span<u8> output(storage.data() + 1, 64 * blocks);
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, 25, 64, 4.0F, expected));
    if (!pernix::execution::openmp_available()) {
        EXPECT_EQ(Codec::FusedCompressor::compress_blocks(input, 4.0F, output, blocks, policy), PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        return;
    }
    EXPECT_EQ(Codec::FusedCompressor::compress_blocks(input, 0.0F, output, blocks, policy), PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(Codec::FusedCompressor::compress_blocks(input, 4.0F, output.first(output.size() - 1), blocks, policy),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(std::all_of(storage.begin(), storage.end(), [](u8 value) { return value == 0xa5; }));
    ASSERT_EQ(Codec::FusedCompressor::compress_blocks(input, 4.0F, output, blocks, policy), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(output.begin(), output.end(), expected.begin()));
    EXPECT_EQ(storage.front(), 0xa5U);
    EXPECT_EQ(storage.back(), 0xa5U);
    ASSERT_EQ(Codec::FusedDecompressor::decompress_blocks(output, 0.25F, restored, blocks, true, policy), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::all_of(restored.begin(), restored.end(), [](float value) { return value == 0.25F; }));
    const auto alias_bytes = std::span<u8>(reinterpret_cast<u8*>(input.data()), input.size() * sizeof(float));
    EXPECT_EQ(Codec::FusedCompressor::compress_blocks(input, 4.0F, alias_bytes, blocks, policy), PERNIX_STATUS_INVALID_ARGUMENT);
}

TEST(ExecutionCodecTest, SingleBlockPolicyOverloadsCoverAllOperationsAndPipelines) {
    using Scalar = pernix::backend::Scalar;
    constexpr unsigned bits = 12;
    constexpr unsigned block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8 / bits;
    using Pipeline = pernix::Pipeline<Scalar, bits, block_bytes, float>;
    using Quant = pernix::Quantizer<Scalar, bits, float>;
    using Dequant = pernix::Dequantizer<Scalar, bits, float>;
    using Pack = pernix::Packer<Scalar, bits, block_bytes, i32>;
    using Unpack = pernix::Unpacker<Scalar, bits, block_bytes>;
    const auto policy = pernix::execution::OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";

    std::vector<float> input(values), output(values), expected_output(values);
    std::vector<i32> codes(values);
    std::vector<u32> raw(values);
    std::vector<u8> packed(block_bytes), expected_packed(block_bytes);
    for (std::size_t index = 0; index < values; ++index)
        input[index] = static_cast<float>(static_cast<int>(index % 31) - 15) / 8.0F;
    ASSERT_TRUE(pernix::validation::compress_oracle<float>(input, bits, block_bytes, 4.0F, expected_packed));

    ASSERT_EQ(Quant::quantize(input, 4.0F, codes, policy), PERNIX_STATUS_OK);
    ASSERT_EQ(Pack::pack(codes, packed, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_packed);
    ASSERT_EQ(Unpack::unpack(packed, raw, policy), PERNIX_STATUS_OK);
    for (std::size_t index = 0; index < values; ++index)
        EXPECT_EQ(raw[index], static_cast<u32>(codes[index]) & pernix::validation::raw_value_mask(bits));
    ASSERT_EQ((Dequant::template dequantize<i32>(codes, 0.25F, output, policy)), PERNIX_STATUS_OK);
    for (std::size_t index = 0; index < values; ++index) EXPECT_EQ(output[index], static_cast<float>(codes[index]) * 0.25F);

    ASSERT_EQ(Pipeline::FusedCompressor::compress(input, 4.0F, packed, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_packed);
    ASSERT_EQ(Pipeline::StagedCompressor::compress(input, 4.0F, packed, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(packed, expected_packed);
    ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected_packed, bits, block_bytes, 1, 0.25F, true, expected_output));
    ASSERT_EQ(Pipeline::FusedDecompressor::decompress(packed, 0.25F, output, true, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected_output);
    ASSERT_EQ(Pipeline::StagedDecompressor::decompress(packed, 0.25F, output, true, policy), PERNIX_STATUS_OK);
    EXPECT_EQ(output, expected_output);
}

TEST(ExecutionCodecTest, SharedDispatcherSupportsConcurrentIndependentCalls) {
    if (!pernix::execution::openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    constexpr unsigned clients = 4;
    constexpr u8 bits = 12;
    constexpr u32 block_bytes = 64;
    constexpr u32 blocks = 19;
    constexpr std::size_t values_per_block = block_bytes * 8 / bits;
    const auto policy = pernix::execution::OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true};
    pernix::Dispatcher dispatcher;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, dispatcher), PERNIX_STATUS_OK);

    std::array<std::vector<float>, clients> inputs, outputs, expected_outputs;
    std::array<std::vector<u8>, clients> packed, expected_packed;
    std::array<pernix_status, clients> statuses{};
    std::array<std::thread, clients> callers;
    for (unsigned client = 0; client < clients; ++client) {
        inputs[client].resize(values_per_block * blocks);
        outputs[client].resize(values_per_block * blocks);
        expected_outputs[client].resize(values_per_block * blocks);
        packed[client].resize(block_bytes * blocks);
        expected_packed[client].resize(block_bytes * blocks);
        for (std::size_t index = 0; index < inputs[client].size(); ++index)
            inputs[client][index] = static_cast<float>(static_cast<int>((index + client) % 31) - 15) / 8.0F;
        ASSERT_TRUE(pernix::validation::compress_oracle<float>(inputs[client], bits, block_bytes, 4.0F, expected_packed[client]));
        ASSERT_TRUE(pernix::validation::dequantize_oracle<float>(expected_packed[client], bits, block_bytes, blocks, 0.25F, true,
                                                                 expected_outputs[client]));
    }
    for (unsigned client = 0; client < clients; ++client) {
        callers[client] = std::thread([&, client] {
            statuses[client] = dispatcher.compress_blocks<float>(bits, block_bytes, inputs[client], 4.0F, packed[client], blocks,
                                                                  policy);
            if (statuses[client] == PERNIX_STATUS_OK)
                statuses[client] = dispatcher.decompress_blocks<float>(bits, block_bytes, packed[client], 0.25F, outputs[client],
                                                                        blocks, true, policy);
        });
    }
    for (auto& caller : callers) caller.join();
    for (unsigned client = 0; client < clients; ++client) {
        EXPECT_EQ(statuses[client], PERNIX_STATUS_OK);
        EXPECT_EQ(packed[client], expected_packed[client]);
        EXPECT_EQ(outputs[client], expected_outputs[client]);
    }
}
