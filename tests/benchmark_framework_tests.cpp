#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <benchmarks/common/benchmark_case.hpp>
#include <benchmarks/common/config.hpp>
#include <gtest/gtest.h>
#include <validation/capabilities.hpp>
#include <validation/contracts.hpp>
#include <validation/datasets.hpp>
#include <validation/execution.hpp>
#include <validation/metrics.hpp>
#include <validation/oracle.hpp>
#include <validation/registry.hpp>
#include <validation/workload.hpp>

namespace {
struct ContractExample {
    template <unsigned Bits>
    void quantize(std::span<const float>, float, std::span<pernix::validation::SignedQuantizedValue>) const {}

    template <unsigned Bits, typename IntegerT>
    void dequantize(std::span<const IntegerT>, float, std::span<float>) const {}

    template <unsigned Bits, std::size_t BlockBytes>
    void pack(std::span<const pernix::validation::RawPackedValue>, std::span<std::uint8_t>) const {}

    template <unsigned Bits, std::size_t BlockBytes>
    void unpack(std::span<const std::uint8_t>, std::span<pernix::validation::RawPackedValue>) const {}

    template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
    int compress_blocks(std::span<const FloatT>, FloatT, std::span<std::uint8_t>, std::uint32_t) const {
        return 0;
    }

    template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
    int decompress_blocks(std::span<const std::uint8_t>, FloatT, std::span<FloatT>, std::uint32_t, bool) const {
        return 0;
    }
};

static_assert(pernix::validation::QuantizerContract<ContractExample, 32, float>);
static_assert(pernix::validation::DequantizerContract<ContractExample, 32, std::uint32_t, float>);
static_assert(pernix::validation::DequantizerContract<ContractExample, 32, std::int32_t, float>);
static_assert(!pernix::validation::DequantizerContract<ContractExample, 32, std::int64_t, float>);
static_assert(pernix::validation::PackerContract<ContractExample, 32, 1024>);
static_assert(pernix::validation::UnpackerContract<ContractExample, 32, 1024>);
static_assert(pernix::validation::CompressorContract<ContractExample, 24, 1024, double>);
static_assert(pernix::validation::DecompressorContract<ContractExample, 24, 1024, double>);
static_assert(!pernix::validation::QuantizerContract<ContractExample, 33, float>);

template <typename FloatT>
void verify_backend_operations(const pernix::validation::BackendDescriptor& descriptor, pernix::Dispatcher& dispatcher) {
    using namespace pernix::validation;
    const auto float_type = std::is_same_v<FloatT, float> ? ValueType::Float32 : ValueType::Float64;
    const auto bits_begin = descriptor.capabilities.common.min_bit_width;
    const auto bits_end   = descriptor.capabilities.common.max_bit_width;

    for (unsigned bits = bits_begin; bits <= bits_end; ++bits) {
        for (const auto block_bytes : kBlockSizes) {
            if (!pernix::internal::dispatch_registry::supports_block_size(descriptor, block_bytes)) {
                continue;
            }
            const std::size_t values_per_block = (static_cast<std::size_t>(block_bytes) * 8U) / bits;
            const auto inverse_scale           = static_cast<FloatT>(signed_maximum(bits));
            const auto scale                   = FloatT{1} / inverse_scale;
            std::vector<FloatT> input(values_per_block);
            ASSERT_TRUE(fill_float_dataset<FloatT>(input, bits, 0x5045524e4958ULL + bits + block_bytes, Distribution::Uniform));

            if (supports_operation(descriptor, Operation::Compress) && supports_value_type(descriptor, Operation::Compress, float_type) &&
                configuration_reason(descriptor, Operation::Compress, static_cast<std::uint8_t>(bits), block_bytes, float_type,
                                     SignMode::NotApplicable) == AvailabilityReason::Available) {
                constexpr std::uint8_t guard_value = 0xa5U;
                std::vector<std::uint8_t> compressed_storage(static_cast<std::size_t>(block_bytes) + 32U, guard_value);
                const std::span<std::uint8_t> compressed(compressed_storage.data(), block_bytes);
                std::vector<std::uint8_t> expected(block_bytes, 0);
                ASSERT_TRUE(compress_oracle<FloatT>(input, bits, block_bytes, inverse_scale, expected));
                ASSERT_EQ(dispatcher.compress_block(static_cast<std::uint8_t>(bits), block_bytes, std::span<const FloatT>(input),
                                                    inverse_scale, compressed),
                          PERNIX_STATUS_OK)
                    << descriptor.name << " bits=" << bits << " block=" << block_bytes;
                EXPECT_TRUE(std::all_of(compressed_storage.begin() + block_bytes, compressed_storage.end(),
                                        [guard_value](const auto value) { return value == guard_value; }))
                    << descriptor.name << " wrote beyond the compressed block, bits=" << bits << " block=" << block_bytes;
                std::vector<std::uint32_t> actual_codes(values_per_block);
                std::vector<std::uint32_t> expected_codes(values_per_block);
                ASSERT_TRUE(unpack_raw_values(compressed, bits, block_bytes, 1, actual_codes));
                ASSERT_TRUE(unpack_raw_values(expected, bits, block_bytes, 1, expected_codes));
                EXPECT_EQ(actual_codes, expected_codes) << descriptor.name << " bits=" << bits << " block=" << block_bytes;
            }

            if (supports_operation(descriptor, Operation::Decompress) &&
                supports_value_type(descriptor, Operation::Decompress, float_type)) {
                std::vector<std::uint8_t> compressed(block_bytes, 0);
                ASSERT_TRUE(
                    fill_packed_dataset(compressed, bits, block_bytes, 1, 0x5349474eULL + bits + block_bytes, Distribution::Uniform));
                for (const auto sign_mode : {SignMode::Signed, SignMode::Unsigned}) {
                    if (!supports_sign_mode(descriptor, Operation::Decompress, sign_mode)) {
                        continue;
                    }
                    const bool sign_values = sign_mode == SignMode::Signed;
                    std::vector<FloatT> expected(values_per_block);
                    std::vector<FloatT> output(values_per_block);
                    ASSERT_TRUE(dequantize_oracle<FloatT>(compressed, bits, block_bytes, 1, scale, sign_values, expected));
                    ASSERT_EQ(dispatcher.decompress_block(static_cast<std::uint8_t>(bits), block_bytes,
                                                          std::span<const std::uint8_t>(compressed), scale, std::span<FloatT>(output),
                                                          sign_values),
                              PERNIX_STATUS_OK)
                        << descriptor.name << " bits=" << bits << " block=" << block_bytes << " sign=" << sign_mode_name(sign_mode);
                    EXPECT_EQ(output, expected)
                        << descriptor.name << " bits=" << bits << " block=" << block_bytes << " sign=" << sign_mode_name(sign_mode);
                }
            }

            constexpr std::uint32_t batch_blocks = 3;
            const auto batch_values              = values_per_block * batch_blocks;
            const auto batch_bytes               = static_cast<std::size_t>(block_bytes) * batch_blocks;
            if (supports_operation(descriptor, Operation::Compress) &&
                configuration_reason(descriptor, Operation::Compress, static_cast<std::uint8_t>(bits), block_bytes, float_type,
                                     SignMode::NotApplicable, true) == AvailabilityReason::Available) {
                std::vector<FloatT> batch_input(batch_values);
                ASSERT_TRUE(fill_float_dataset<FloatT>(batch_input, bits, 0x4241544348ULL + bits + block_bytes, Distribution::Uniform));
                std::vector<std::uint8_t> guarded_batch(batch_bytes + 32U, 0xa5U);
                const std::span<std::uint8_t> batch_output(guarded_batch.data(), batch_bytes);
                std::vector<std::uint8_t> batch_expected(batch_bytes);
                std::vector<std::uint32_t> batch_actual_codes(batch_values);
                std::vector<std::uint32_t> batch_expected_codes(batch_values);
                ASSERT_TRUE(compress_oracle<FloatT>(batch_input, bits, block_bytes, inverse_scale, batch_expected));
                ASSERT_EQ(dispatcher.compress_blocks(static_cast<std::uint8_t>(bits), block_bytes, std::span<const FloatT>(batch_input),
                                                     inverse_scale, batch_output, batch_blocks),
                          PERNIX_STATUS_OK)
                    << descriptor.name << " bits=" << bits << " block=" << block_bytes;
                EXPECT_TRUE(
                    std::all_of(guarded_batch.begin() + batch_bytes, guarded_batch.end(), [](const auto value) { return value == 0xa5U; }))
                    << descriptor.name << " batch write exceeded output, bits=" << bits << " block=" << block_bytes;
                ASSERT_TRUE(unpack_raw_values(batch_output, bits, block_bytes, batch_blocks, batch_actual_codes));
                ASSERT_TRUE(unpack_raw_values(batch_expected, bits, block_bytes, batch_blocks, batch_expected_codes));
                EXPECT_EQ(batch_actual_codes, batch_expected_codes)
                    << descriptor.name << " batch bits=" << bits << " block=" << block_bytes;
            }

            if (supports_operation(descriptor, Operation::Decompress) &&
                supports_value_type(descriptor, Operation::Decompress, float_type)) {
                std::vector<std::uint8_t> batch_compressed(batch_bytes);
                ASSERT_TRUE(fill_packed_dataset(batch_compressed, bits, block_bytes, batch_blocks, 0x4241544348ULL + bits + block_bytes,
                                                Distribution::Uniform));
                for (const auto sign_mode : {SignMode::Signed, SignMode::Unsigned}) {
                    if (!supports_sign_mode(descriptor, Operation::Decompress, sign_mode)) {
                        continue;
                    }
                    const bool sign_values = sign_mode == SignMode::Signed;
                    std::vector<FloatT> batch_expected(batch_values);
                    std::vector<FloatT> batch_output(batch_values);
                    ASSERT_TRUE(
                        dequantize_oracle<FloatT>(batch_compressed, bits, block_bytes, batch_blocks, scale, sign_values, batch_expected));
                    ASSERT_EQ(dispatcher.decompress_blocks(static_cast<std::uint8_t>(bits), block_bytes,
                                                           std::span<const std::uint8_t>(batch_compressed), scale,
                                                           std::span<FloatT>(batch_output), batch_blocks, sign_values),
                              PERNIX_STATUS_OK)
                        << descriptor.name << " bits=" << bits << " block=" << block_bytes << " sign=" << sign_mode_name(sign_mode);
                    EXPECT_EQ(batch_output, batch_expected)
                        << descriptor.name << " batch bits=" << bits << " block=" << block_bytes << " sign=" << sign_mode_name(sign_mode);
                }
            }
        }
    }
}

TEST(BenchmarkFramework, FrameworkRepresentsAllBitWidths) {
    using namespace pernix::validation;
    ASSERT_EQ(kFrameworkBitWidths.size(), 32U);
    EXPECT_EQ(kFrameworkBitWidths.front(), 1U);
    EXPECT_EQ(kFrameworkBitWidths.back(), 32U);
    EXPECT_FALSE(is_framework_bit_width(0));
    EXPECT_TRUE(is_framework_bit_width(1));
    EXPECT_TRUE(is_framework_bit_width(32));
    EXPECT_FALSE(is_framework_bit_width(33));

    std::array<unsigned, 32> seen{};
    for_each_framework_bit_width([&seen](const std::uint8_t bits) { ++seen[bits - 1U]; });
    for (const auto count : seen) {
        EXPECT_EQ(count, 1U);
    }
}

TEST(BenchmarkFramework, SharedRegistryDescribesAvailableOperations) {
    using namespace pernix::validation;
    EXPECT_EQ(kOperations.size(), 6U);
    EXPECT_EQ(operation_name(Operation::Compress), "compress");
    EXPECT_EQ(operation_name(Operation::Decompress), "decompress");
    EXPECT_EQ(operation_name(Operation::Quantize), "quantize");
    EXPECT_EQ(operation_name(Operation::Dequantize), "dequantize");
    EXPECT_EQ(operation_name(Operation::Pack), "pack");
    EXPECT_EQ(operation_name(Operation::Unpack), "unpack");

    const auto backends = registered_backends();
    ASSERT_FALSE(backends.empty());
    for (const auto& descriptor : backends) {
        EXPECT_FALSE(descriptor.name.empty());
        EXPECT_FALSE(architecture_name(descriptor.backend).empty());
        if (descriptor.name == "arm64-sve2") {
            EXPECT_FALSE(supports_operation(descriptor, Operation::Compress));
            EXPECT_FALSE(supports_operation(descriptor, Operation::Decompress));
            EXPECT_FALSE(supports_operation(descriptor, Operation::Pack));
            EXPECT_FALSE(supports_operation(descriptor, Operation::Unpack));
            EXPECT_FALSE(is_thread_safe(descriptor));
            EXPECT_FALSE(supports_native_batch(descriptor));
            continue;
        }
        const bool legacy_decompression_only = descriptor.backend == pernix::Backend::Arm64Neon;
        EXPECT_EQ(supports_operation(descriptor, Operation::Compress), !legacy_decompression_only);
        EXPECT_TRUE(supports_operation(descriptor, Operation::Decompress));
        const bool scalar_stages = descriptor.backend == pernix::Backend::Fallback;
        EXPECT_EQ(supports_operation(descriptor, Operation::Quantize), scalar_stages);
        EXPECT_EQ(supports_operation(descriptor, Operation::Dequantize), scalar_stages);
        EXPECT_EQ(supports_operation(descriptor, Operation::Pack), scalar_stages);
        EXPECT_EQ(supports_operation(descriptor, Operation::Unpack), scalar_stages);
        EXPECT_TRUE(is_thread_safe(descriptor));
        EXPECT_TRUE(supports_native_batch(descriptor));
    }
}

TEST(BenchmarkFramework, StageContractsPreserveSignedAndUnsignedIntermediateTypes) {
    using namespace pernix::validation;
    const auto* scalar = find_backend(pernix::Backend::Fallback);
    ASSERT_NE(scalar, nullptr);
    auto staged = *scalar;
    EXPECT_TRUE(supports_operation(staged, Operation::Quantize));
    EXPECT_TRUE(supports_operation(staged, Operation::Dequantize));
    EXPECT_TRUE(supports_operation(staged, Operation::Pack));
    EXPECT_TRUE(supports_operation(staged, Operation::Unpack));

    EXPECT_TRUE(supports_value_type(staged, Operation::Quantize, ValueType::Float32));
    EXPECT_FALSE(supports_value_type(staged, Operation::Quantize, ValueType::Signed32));
    EXPECT_TRUE(supports_value_type(staged, Operation::Dequantize, ValueType::Float64));
    EXPECT_TRUE(supports_sign_mode(staged, Operation::Dequantize, SignMode::Signed));
    EXPECT_TRUE(supports_sign_mode(staged, Operation::Dequantize, SignMode::Unsigned));
    EXPECT_TRUE(supports_value_type(staged, Operation::Pack, ValueType::Signed32));
    EXPECT_TRUE(supports_value_type(staged, Operation::Pack, ValueType::Raw32));
    EXPECT_TRUE(supports_value_type(staged, Operation::Unpack, ValueType::Signed32));
    EXPECT_TRUE(supports_value_type(staged, Operation::Unpack, ValueType::Raw32));
    EXPECT_FALSE(supports_value_type(staged, Operation::Pack, ValueType::Float32));
}

TEST(BenchmarkFramework, CapabilityFilteringTracksScalarWidthsAndUnsafeSimdConfigurations) {
    using namespace pernix::validation;
    const auto* scalar = find_backend(pernix::Backend::Fallback);
    ASSERT_NE(scalar, nullptr);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 24, 64, ValueType::Float32, SignMode::NotApplicable),
              AvailabilityReason::Available);
    const auto* avx2 = find_backend(pernix::Backend::X86Avx2);
    if (avx2 != nullptr) {
        EXPECT_EQ(configuration_reason(*avx2, Operation::Compress, 17, 64, ValueType::Float32, SignMode::NotApplicable),
                  AvailabilityReason::Available);
        EXPECT_EQ(configuration_reason(*avx2, Operation::Compress, 17, 256, ValueType::Float32, SignMode::NotApplicable),
                  AvailabilityReason::OperationConfigurationUnsupported);
        EXPECT_EQ(configuration_reason(*avx2, Operation::Compress, 1, 64, ValueType::Float32, SignMode::NotApplicable),
                  AvailabilityReason::OperationConfigurationUnsupported);
    }
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 25, 64, ValueType::Float32, SignMode::NotApplicable),
              AvailabilityReason::Available);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 32, 1024, ValueType::Float64, SignMode::NotApplicable),
              AvailabilityReason::Available);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Quantize, 32, 64, ValueType::Float32, SignMode::NotApplicable),
              AvailabilityReason::Available);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Pack, 32, 1024, ValueType::Raw32, SignMode::NotApplicable),
              AvailabilityReason::Available);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 12, 96, ValueType::Float32, SignMode::NotApplicable),
              AvailabilityReason::BlockSizeUnsupported);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 12, 64, ValueType::Float64, SignMode::NotApplicable, true, true),
              AvailabilityReason::Available);
    EXPECT_EQ(configuration_reason(*scalar, Operation::Compress, 12, 64, ValueType::Float32, SignMode::Signed),
              AvailabilityReason::SignModeUnsupported);

    const auto unsupported_features = pernix::internal::CpuFeatures{};
    auto synthetic                  = *scalar;
    synthetic.capabilities.common.required_cpu_features = 1U << 31U;
    EXPECT_FALSE(runtime_supported(synthetic, unsupported_features));
    EXPECT_EQ(availability_reason(synthetic, unsupported_features), AvailabilityReason::RuntimeCpuUnsupported);

    auto without_batch = *scalar;
    without_batch.capabilities.operations_and_types =
        static_cast<std::uint16_t>(without_batch.capabilities.operations_and_types & ~pernix::internal::dispatch_registry::CapabilityBatch);
    EXPECT_EQ(configuration_reason(without_batch, Operation::Compress, 12, 64, ValueType::Float32, SignMode::NotApplicable, true),
              AvailabilityReason::NativeBatchUnsupported);
    auto not_thread_safe                              = *scalar;
    not_thread_safe.capabilities.operations_and_types = static_cast<std::uint16_t>(
        not_thread_safe.capabilities.operations_and_types & ~pernix::internal::dispatch_registry::CapabilityThreadSafe);
    EXPECT_EQ(configuration_reason(not_thread_safe, Operation::Compress, 12, 64, ValueType::Float32, SignMode::NotApplicable, true, true),
              AvailabilityReason::ThreadSafetyUnsupported);

    const auto avx512_status = backend_availability(pernix::Backend::X86Avx512Vbmi);
    if (find_backend(pernix::Backend::X86Avx512Vbmi) == nullptr) {
        EXPECT_EQ(avx512_status, AvailabilityReason::NotCompiled);
    } else if (!runtime_supported(*find_backend(pernix::Backend::X86Avx512Vbmi))) {
        EXPECT_EQ(avx512_status, AvailabilityReason::RuntimeCpuUnsupported);
    } else {
        EXPECT_EQ(avx512_status, AvailabilityReason::Available);
    }
}

TEST(BenchmarkFramework, DeterministicGeneratorsRepeatAcrossCalls) {
    using namespace pernix::validation;
    std::array<float, 128> first{};
    std::array<float, 128> second{};
    ASSERT_TRUE(fill_float_dataset<float>(first, 12, 0x123456789abcdef0ULL, Distribution::Uniform));
    ASSERT_TRUE(fill_float_dataset<float>(second, 12, 0x123456789abcdef0ULL, Distribution::Uniform));
    EXPECT_EQ(first, second);

    std::array<float, 128> correlated_a{};
    std::array<float, 128> correlated_b{};
    ASSERT_TRUE(fill_float_dataset<float>(correlated_a, 12, 0x123456789abcdef0ULL, Distribution::Correlated));
    ASSERT_TRUE(fill_float_dataset<float>(correlated_b, 12, 0x123456789abcdef0ULL, Distribution::Correlated));
    EXPECT_EQ(correlated_a, correlated_b);
    for (std::size_t i = 1; i < correlated_a.size(); ++i) {
        EXPECT_LE(std::abs(correlated_a[i] - correlated_a[i - 1]), 0.010001F);
    }

    std::array<std::uint32_t, 128> raw_first{};
    std::array<std::uint32_t, 128> raw_second{};
    ASSERT_TRUE(fill_raw_dataset(raw_first, 24, 42, Distribution::Uniform));
    ASSERT_TRUE(fill_raw_dataset(raw_second, 24, 42, Distribution::Uniform));
    EXPECT_EQ(raw_first, raw_second);
    EXPECT_TRUE(std::all_of(raw_first.begin(), raw_first.end(), [](const auto value) { return value <= 0x00ffffffU; }));
}

TEST(BenchmarkFramework, ExceptionalFloatDatasetsAreDeterministicAndCoverContracts) {
    using namespace pernix::validation;
    std::array<double, 16> values{};
    ASSERT_TRUE(fill_float_dataset<double>(values, 12, 9, Distribution::Exceptional));
    EXPECT_EQ(values[0], 0.0);
    EXPECT_FALSE(std::signbit(values[0]));
    EXPECT_EQ(values[1], 0.0);
    EXPECT_TRUE(std::signbit(values[1]));
    EXPECT_TRUE(std::isnan(values[2]));
    EXPECT_EQ(values[3], std::numeric_limits<double>::infinity());
    EXPECT_EQ(values[4], -std::numeric_limits<double>::infinity());
    EXPECT_EQ(values[5], std::numeric_limits<double>::denorm_min());
    EXPECT_EQ(values[6], std::nextafter(0.5, 1.0));
    EXPECT_EQ(values[7], 2.0);
    Distribution parsed{};
    EXPECT_TRUE(parse_distribution("correlated", parsed));
    EXPECT_EQ(parsed, Distribution::Correlated);
    EXPECT_TRUE(parse_distribution("exceptional", parsed));
    EXPECT_EQ(parsed, Distribution::Exceptional);
}

TEST(BenchmarkFramework, BitOracleMatchesGoldenPackingAndRoundTrips) {
    using namespace pernix::validation;
    constexpr unsigned bit_width           = 3;
    constexpr std::size_t block_bytes      = 64;
    constexpr std::size_t values_per_block = block_bytes * 8U / bit_width;
    std::array<std::uint32_t, values_per_block> values{};
    values[0] = 0;
    values[1] = 1;
    values[2] = 2;
    std::array<std::uint8_t, block_bytes> packed{};
    ASSERT_TRUE(pack_raw_values(values, bit_width, block_bytes, packed));
    EXPECT_EQ(packed[0], 0x88U);

    std::array<std::uint32_t, values_per_block> unpacked{};
    ASSERT_TRUE(unpack_raw_values(packed, bit_width, block_bytes, 1, unpacked));
    EXPECT_EQ(values, unpacked);
    EXPECT_EQ(interpret_signed(0x7fU, 7), -1);
    EXPECT_EQ(interpret_signed(0x80000000U, 32), std::numeric_limits<std::int32_t>::min());

    std::array<std::uint32_t, 16> full_width_values{};
    full_width_values[0] = std::numeric_limits<std::uint32_t>::max();
    std::array<std::uint8_t, 64> full_width_packed{};
    ASSERT_TRUE(pack_raw_values(full_width_values, 32, 64, full_width_packed));
    std::array<float, 16> unsigned_values{};
    std::array<float, 16> signed_values{};
    ASSERT_TRUE(dequantize_oracle<float>(full_width_packed, 32, 64, 1, 1.0F, false, unsigned_values));
    ASSERT_TRUE(dequantize_oracle<float>(full_width_packed, 32, 64, 1, 1.0F, true, signed_values));
    EXPECT_EQ(unsigned_values[0], static_cast<float>(std::numeric_limits<std::uint32_t>::max()));
    EXPECT_EQ(signed_values[0], -1.0F);
}

TEST(BenchmarkFramework, WorkloadAndMetricCalculationsUseActualBlockCounts) {
    using namespace pernix::validation;
    const auto compress = make_workload(Operation::Compress, 12, 64, sizeof(float), 4096);
    ASSERT_TRUE(compress.has_value());
    EXPECT_EQ(compress->values_per_block, 42U);
    EXPECT_EQ(compress->blocks, 25U);
    EXPECT_EQ(compress->values, 1050U);
    EXPECT_EQ(compress->logical_bytes, 4200U);
    EXPECT_EQ(compress->input_bytes, 4200U);
    EXPECT_EQ(compress->output_bytes, 1600U);
    EXPECT_EQ(compress->buffer_footprint_bytes, 5800U);
    EXPECT_DOUBLE_EQ(calculate_metrics(*compress, 2.0).compression_ratio, 2.625);

    const auto decompress = make_workload(Operation::Decompress, 12, 64, sizeof(float), 4096);
    ASSERT_TRUE(decompress.has_value());
    EXPECT_EQ(decompress->input_bytes, 1600U);
    EXPECT_EQ(decompress->output_bytes, 4200U);

    const auto single = make_workload(Operation::Compress, 12, 64, sizeof(double), 0, true);
    ASSERT_TRUE(single.has_value());
    EXPECT_EQ(single->blocks, 1U);
    EXPECT_EQ(single->values, 42U);
    EXPECT_EQ(single->logical_bytes, 336U);

    const auto metrics = calculate_metrics(*compress, 2.0);
    EXPECT_DOUBLE_EQ(metrics.values_per_second, 525.0);
    EXPECT_DOUBLE_EQ(metrics.blocks_per_second, 12.5);
    EXPECT_DOUBLE_EQ(metrics.nanoseconds_per_value, 2.0e9 / 1050.0);
    EXPECT_DOUBLE_EQ(metrics.input_gib_per_second, 4200.0 / 2.0 / 1073741824.0);
    EXPECT_DOUBLE_EQ(metrics.output_gib_per_second, 1600.0 / 2.0 / 1073741824.0);

    std::uint64_t ignored = 0;
    EXPECT_FALSE(checked_multiply(std::numeric_limits<std::uint64_t>::max(), 2, ignored));
    EXPECT_FALSE(make_workload(Operation::Compress, 12, 64, sizeof(float), std::numeric_limits<std::uint64_t>::max()).has_value());
}

TEST(BenchmarkFramework, BenchmarkNamesEncodeOnlyApplicableDimensions) {
    using namespace pernix::benchmarks;
    const auto* scalar = pernix::validation::find_backend(pernix::Backend::Fallback);
    ASSERT_NE(scalar, nullptr);
    BenchmarkCase compression{
        scalar,
        pernix::validation::Operation::Compress,
        pernix::validation::ValueType::Float32,
        pernix::validation::SignMode::NotApplicable,
        pernix::validation::ExecutionPolicy::Sequential,
        MeasurementMode::Kernel,
        pernix::validation::Distribution::Uniform,
        12,
        64,
        {4096, false},
        7,
        1
    };
    BenchmarkCase api           = compression;
    api.measurement_mode        = MeasurementMode::Api;
    BenchmarkCase staged        = compression;
    staged.pipeline_strategy   = PipelineStrategy::Staged;
    BenchmarkCase register_fused = compression;
    register_fused.pipeline_strategy = PipelineStrategy::RegisterFused;
    register_fused.fusion_backend = pernix::internal::dispatch_registry::find_fusion_backend(
        pernix::internal::dispatch_registry::FusionBackend::X86Avx2Avx2);
    ASSERT_NE(register_fused.fusion_backend, nullptr);
    BenchmarkCase decompression = compression;
    decompression.operation     = pernix::validation::Operation::Decompress;
    decompression.sign_mode     = pernix::validation::SignMode::Unsigned;
    const auto compression_name = benchmark_name(compression);
    EXPECT_NE(compression_name.find("/compress/kernel/f32/"), std::string::npos);
    EXPECT_EQ(compression_name.find("/signed/"), std::string::npos);
    EXPECT_NE(benchmark_name(api), compression_name);
    EXPECT_NE(benchmark_name(staged).find("/pipeline:staged/"), std::string::npos);
    EXPECT_NE(benchmark_name(register_fused).find("cpu/x86-avx2+x86-avx2/compress/kernel/f32/pipeline:register-fused/"),
              std::string::npos);
    EXPECT_NE(benchmark_name(decompression).find("/decompress/kernel/f32/unsigned/"), std::string::npos);
    EXPECT_EQ(benchmark_name(compression).find("threads:"), std::string::npos);

    BenchmarkCase quantization = compression;
    quantization.operation     = pernix::validation::Operation::Quantize;
    const auto quantization_name = benchmark_name(quantization);
    EXPECT_NE(quantization_name.find("/quantize/kernel/f32/bits:12/size:4096"), std::string::npos);
    EXPECT_EQ(quantization_name.find("/block:"), std::string::npos);
    BenchmarkCase packing = compression;
    packing.operation      = pernix::validation::Operation::Pack;
    packing.value_type     = pernix::validation::ValueType::Raw32;
    EXPECT_NE(benchmark_name(packing).find("/pack/kernel/u32/bits:12/block:64"), std::string::npos);

    compression.execution_policy  = pernix::validation::ExecutionPolicy::OpenMp;
    compression.requested_threads = 4;
    EXPECT_NE(benchmark_name(compression).find("/openmp/threads:4"), std::string::npos);
}

TEST(BenchmarkFramework, NeonMixedPipelineNamesPreserveStageOrder) {
    using namespace pernix::benchmarks;
    using StageBackend = pernix::internal::dispatch_registry::StageBackend;
    const auto* scalar = pernix::validation::find_backend(pernix::Backend::Fallback);
    const auto* scalar_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Scalar);
    const auto* neon_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Neon);
    ASSERT_NE(scalar, nullptr);
    ASSERT_NE(scalar_stages, nullptr);
    ASSERT_NE(neon_stages, nullptr);

    BenchmarkCase benchmark_case{
        scalar,
        pernix::validation::Operation::Compress,
        pernix::validation::ValueType::Float32,
        pernix::validation::SignMode::NotApplicable,
        pernix::validation::ExecutionPolicy::Sequential,
        MeasurementMode::Kernel,
        pernix::validation::Distribution::Uniform,
        12,
        64,
        {4096, false},
        7,
        1
    };
    benchmark_case.pipeline_strategy = PipelineStrategy::Staged;

    benchmark_case.stage_backend = neon_stages;
    benchmark_case.stage_backend_secondary = scalar_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-neon+scalar/compress/"), std::string::npos);

    benchmark_case.stage_backend = scalar_stages;
    benchmark_case.stage_backend_secondary = neon_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/scalar+arm64-neon/compress/"), std::string::npos);

    benchmark_case.stage_backend = neon_stages;
    benchmark_case.stage_backend_secondary = neon_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-neon+arm64-neon/compress/"), std::string::npos);

    benchmark_case.operation = pernix::validation::Operation::Decompress;
    benchmark_case.sign_mode = pernix::validation::SignMode::Signed;
    benchmark_case.stage_backend = neon_stages;
    benchmark_case.stage_backend_secondary = scalar_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/scalar+arm64-neon/decompress/"), std::string::npos);

    benchmark_case.stage_backend = scalar_stages;
    benchmark_case.stage_backend_secondary = neon_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-neon+scalar/decompress/"), std::string::npos);
}

TEST(BenchmarkFramework, SveAndMixedArmPipelineNamesPreserveStageOrder) {
    using namespace pernix::benchmarks;
    using StageBackend = pernix::internal::dispatch_registry::StageBackend;
    const auto* scalar = pernix::validation::find_backend(pernix::Backend::Fallback);
    const auto* scalar_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Scalar);
    const auto* neon_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Neon);
    const auto* sve_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Sve);
    const auto* sve2_stages = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::Arm64Sve2);
    ASSERT_NE(scalar, nullptr);
    ASSERT_NE(scalar_stages, nullptr);
    ASSERT_NE(neon_stages, nullptr);
    ASSERT_NE(sve_stages, nullptr);
    ASSERT_NE(sve2_stages, nullptr);

    BenchmarkCase benchmark_case{
        scalar,
        pernix::validation::Operation::Compress,
        pernix::validation::ValueType::Float32,
        pernix::validation::SignMode::NotApplicable,
        pernix::validation::ExecutionPolicy::Sequential,
        MeasurementMode::Kernel,
        pernix::validation::Distribution::Uniform,
        12,
        64,
        {4096, false},
        7,
        1
    };
    benchmark_case.pipeline_strategy = PipelineStrategy::Staged;

    benchmark_case.stage_backend = sve_stages;
    benchmark_case.stage_backend_secondary = scalar_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-sve+scalar/compress/"), std::string::npos);

    benchmark_case.stage_backend = scalar_stages;
    benchmark_case.stage_backend_secondary = sve2_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/scalar+arm64-sve2/compress/"), std::string::npos);

    benchmark_case.stage_backend = sve_stages;
    benchmark_case.stage_backend_secondary = sve2_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-sve+arm64-sve2/compress/"), std::string::npos);

    benchmark_case.stage_backend = scalar_stages;
    benchmark_case.stage_backend_secondary = sve_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/scalar+arm64-sve/compress/"), std::string::npos);

    benchmark_case.stage_backend = sve_stages;
    benchmark_case.stage_backend_secondary = sve_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-sve+arm64-sve/compress/"), std::string::npos);

    benchmark_case.stage_backend_secondary = neon_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-sve+arm64-neon/compress/"), std::string::npos);

    benchmark_case.stage_backend = neon_stages;
    benchmark_case.stage_backend_secondary = sve_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-neon+arm64-sve/compress/"), std::string::npos);

    benchmark_case.operation = pernix::validation::Operation::Decompress;
    benchmark_case.sign_mode = pernix::validation::SignMode::Signed;
    benchmark_case.stage_backend = sve_stages;
    benchmark_case.stage_backend_secondary = scalar_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/scalar+arm64-sve/decompress/"), std::string::npos);

    benchmark_case.stage_backend = scalar_stages;
    benchmark_case.stage_backend_secondary = sve2_stages;
    EXPECT_NE(benchmark_name(benchmark_case).find("cpu/arm64-sve2+scalar/decompress/"), std::string::npos);
}

TEST(BenchmarkFramework, CustomBenchmarkOptionsRejectInvalidValues) {
    using namespace pernix::benchmarks;
    auto verify_error = [](const char* argument) {
        int argc       = 2;
        char program[] = "pernix-bench";
        char* argv[]   = {program, const_cast<char*>(argument), nullptr};
        Options options;
        std::string error;
        EXPECT_FALSE(parse_custom_options(argc, argv, options, error));
        EXPECT_FALSE(error.empty());
    };
    verify_error("--pernix-bits=0");
    verify_error("--pernix-blocks=96");
    verify_error("--pernix-sizes=0");
    verify_error("--pernix-threads=1,0");
    verify_error("--pernix-cuda-device=-1");
    verify_error("--pernix-unknown=value");

    int argc = 2;
    char program[] = "pernix-bench";
    char device[] = "--pernix-cuda-device=2";
    char* argv[] = {program, device, nullptr};
    Options options;
    std::string error;
    ASSERT_TRUE(parse_custom_options(argc, argv, options, error)) << error;
    EXPECT_EQ(options.cuda_device_ordinal, 2);
}

TEST(BenchmarkFramework, StaticPartitionsCoverEachBlockExactlyOnce) {
    using namespace pernix::validation;
    for (std::uint64_t blocks = 0; blocks <= 100; ++blocks) {
        for (std::uint64_t partitions = 1; partitions <= 16; ++partitions) {
            std::vector<unsigned> seen(static_cast<std::size_t>(blocks), 0);
            for (std::uint64_t partition = 0; partition < partitions; ++partition) {
                const auto range = partition_blocks(blocks, partitions, partition);
                for (std::uint64_t block = range.first; block < range.first + range.count; ++block) {
                    ++seen[static_cast<std::size_t>(block)];
                }
            }
            EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](const auto count) { return count == 1U; }))
                << "blocks=" << blocks << " partitions=" << partitions;
        }
    }
    EXPECT_EQ(partition_blocks(17, 3, 0).count, 6U);
    EXPECT_EQ(partition_blocks(17, 3, 1).count, 6U);
    EXPECT_EQ(partition_blocks(17, 3, 2).count, 5U);
}

TEST(BenchmarkFramework, RegisteredCodecOperationsMatchIndependentOracle) {
    using namespace pernix::validation;
    for (const auto& descriptor : registered_backends()) {
        // The legacy fused Arm64Neon descriptor is intentionally decompression-only;
        // Dispatcher::create resolves a compressor and cannot represent that partial backend.
        if (!runtime_supported(descriptor) || !supports_operation(descriptor, Operation::Compress)) {
            continue;
        }
        pernix::Dispatcher dispatcher;
        ASSERT_EQ(pernix::Dispatcher::create(descriptor.backend, dispatcher), PERNIX_STATUS_OK) << descriptor.name;
        SCOPED_TRACE(std::string(descriptor.name));
        verify_backend_operations<float>(descriptor, dispatcher);
        verify_backend_operations<double>(descriptor, dispatcher);
    }
}

TEST(BenchmarkFramework, OpenMpPolicyMatchesSequentialRanges) {
    using namespace pernix::validation;
    constexpr std::uint64_t blocks = 37;
    std::vector<std::uint64_t> sequential(static_cast<std::size_t>(blocks), 0);
    std::vector<std::uint64_t> parallel(static_cast<std::size_t>(blocks), 0);
    const auto sequential_status =
        execute_block_ranges(ExecutionPolicy::Sequential, blocks, 1, [&sequential](const std::uint64_t first, const std::uint64_t count) {
            for (std::uint64_t index = first; index < first + count; ++index) {
                sequential[static_cast<std::size_t>(index)] = index + 10U;
            }
            return 0;
        });
    EXPECT_EQ(sequential_status, 0);
#if defined(PERNIX_BENCHMARK_OPENMP)
    unsigned actual_threads    = 0;
    const auto parallel_status = execute_block_ranges(
        ExecutionPolicy::OpenMp, blocks, 4,
        [&parallel](const std::uint64_t first, const std::uint64_t count) {
            for (std::uint64_t index = first; index < first + count; ++index) {
                parallel[static_cast<std::size_t>(index)] = index + 10U;
            }
            return 0;
        },
        &actual_threads);
    EXPECT_EQ(parallel_status, 0);
    EXPECT_GE(actual_threads, 1U);
    EXPECT_EQ(parallel, sequential);
#else
    EXPECT_EQ(execute_block_ranges(ExecutionPolicy::OpenMp, blocks, 4, [](std::uint64_t, std::uint64_t) { return 0; }), -1);
#endif
}

TEST(BenchmarkFramework, OpenMpCodecOutputMatchesSequentialForSmallAndRemainderBatches) {
    using namespace pernix::validation;
#if defined(PERNIX_BENCHMARK_OPENMP)
    constexpr std::uint8_t bits              = 12;
    constexpr std::uint32_t block_bytes      = 64;
    constexpr std::uint64_t values_per_block = (block_bytes * 8U) / bits;
    pernix::Dispatcher dispatcher;
    ASSERT_EQ(pernix::Dispatcher::create(pernix::Backend::Fallback, dispatcher), PERNIX_STATUS_OK);

    for (const std::uint32_t blocks : {1U, 3U, 7U, 17U}) {
        std::vector<float> values(static_cast<std::size_t>(blocks * values_per_block));
        ASSERT_TRUE(fill_float_dataset<float>(values, bits, 0xabcdef123456ULL + blocks, Distribution::Uniform));
        std::vector<std::uint8_t> sequential_packed(static_cast<std::size_t>(blocks * block_bytes));
        std::vector<std::uint8_t> parallel_packed(sequential_packed.size());
        ASSERT_EQ(dispatcher.compress_blocks(bits, block_bytes, std::span<const float>(values), 2047.0F,
                                             std::span<std::uint8_t>(sequential_packed), blocks),
                  PERNIX_STATUS_OK);

        for (const unsigned threads : {1U, 4U, 8U}) {
            std::fill(parallel_packed.begin(), parallel_packed.end(), std::uint8_t{0});
            const auto compress_status =
                execute_block_ranges(ExecutionPolicy::OpenMp, blocks, threads, [&](const std::uint64_t first, const std::uint64_t count) {
                    const auto value_offset = static_cast<std::size_t>(first * values_per_block);
                    const auto value_count  = static_cast<std::size_t>(count * values_per_block);
                    const auto byte_offset  = static_cast<std::size_t>(first * block_bytes);
                    const auto byte_count   = static_cast<std::size_t>(count * block_bytes);
                    return static_cast<int>(dispatcher.compress_blocks(
                        bits, block_bytes, std::span<const float>(values.data() + value_offset, value_count), 2047.0F,
                        std::span<std::uint8_t>(parallel_packed.data() + byte_offset, byte_count), static_cast<std::uint32_t>(count)));
                });
            ASSERT_EQ(compress_status, 0);
            EXPECT_EQ(parallel_packed, sequential_packed) << "blocks=" << blocks << " threads=" << threads;

            std::vector<float> sequential_values(static_cast<std::size_t>(blocks * values_per_block));
            std::vector<float> parallel_values(sequential_values.size());
            ASSERT_EQ(dispatcher.decompress_blocks(bits, block_bytes, std::span<const std::uint8_t>(sequential_packed), 1.0F / 2047.0F,
                                                   std::span<float>(sequential_values), blocks, true),
                      PERNIX_STATUS_OK);
            const auto decompress_status =
                execute_block_ranges(ExecutionPolicy::OpenMp, blocks, threads, [&](const std::uint64_t first, const std::uint64_t count) {
                    const auto byte_offset  = static_cast<std::size_t>(first * block_bytes);
                    const auto byte_count   = static_cast<std::size_t>(count * block_bytes);
                    const auto value_offset = static_cast<std::size_t>(first * values_per_block);
                    const auto value_count  = static_cast<std::size_t>(count * values_per_block);
                    return static_cast<int>(dispatcher.decompress_blocks(
                        bits, block_bytes, std::span<const std::uint8_t>(parallel_packed.data() + byte_offset, byte_count), 1.0F / 2047.0F,
                        std::span<float>(parallel_values.data() + value_offset, value_count), static_cast<std::uint32_t>(count), true));
                });
            ASSERT_EQ(decompress_status, 0);
            EXPECT_EQ(parallel_values, sequential_values) << "blocks=" << blocks << " threads=" << threads;
        }
    }
#else
    GTEST_SKIP() << "OpenMP benchmark execution is disabled in this build";
#endif
}
}  // namespace
