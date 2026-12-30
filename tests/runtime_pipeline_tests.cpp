#include <pernix/pernix.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <utility>
#include <vector>

#include <validation/oracle.hpp>

namespace {
using namespace pernix;

constexpr const auto& kBlockSizes = pernix::detail::supported_block_sizes;

bool stage_available(const StageBackend backend) {
    const auto* descriptor = internal::dispatch_registry::find_stage_backend(backend);
    return descriptor != nullptr && internal::dispatch_registry::stage_runtime_supported(
        *descriptor, internal::get_cached_cpu_features());
}

std::pair<StageBackend, StageBackend> choose_stage_pair() {
    constexpr std::array numerical_candidates{StageBackend::X86Avx2, StageBackend::Arm64Sve,
                                               StageBackend::Arm64Neon, StageBackend::Scalar};
    constexpr std::array integer_candidates{StageBackend::X86Bmi2, StageBackend::Arm64Sve2,
                                            StageBackend::Arm64Neon, StageBackend::X86Avx2,
                                            StageBackend::Scalar};
    for (const auto numerical : numerical_candidates) {
        for (const auto integer : integer_candidates) {
            if (!stage_available(numerical) || !stage_available(integer)) continue;
            detail::RuntimeStageFunctions functions;
            const auto status = detail::resolve_runtime_stage_functions(numerical, integer, 7, 64, &functions);
            if (status == PERNIX_STATUS_OK) return {numerical, integer};
        }
    }
    return {StageBackend::Scalar, StageBackend::Scalar};
}

template <typename FloatT>
void check_runtime_pair_matches_scalar(const StageBackend numerical, const StageBackend integer) {
    for (u8 bits = 1; bits <= 32; ++bits) {
        for (const u32 block_bytes : kBlockSizes) {
            const usize values_per_block = detail::elements_per_block(bits, block_bytes);
            constexpr u32 blocks = 2;
            std::vector<FloatT> input(values_per_block * blocks);
            for (usize index = 0; index < input.size(); ++index) {
                const i32 centered = static_cast<i32>((index * 19U + bits * 11U) % 181U) - 90;
                input[index] = static_cast<FloatT>(centered) / FloatT{7};
            }

            RuntimePipelineRequest scalar_request{bits, block_bytes, StageBackend::Scalar, StageBackend::Scalar,
                                                  PipelineStrategy::Staged};
            RuntimePipelineRequest mixed_request{bits, block_bytes, numerical, integer, PipelineStrategy::Staged};
            RuntimePipelineDispatcher scalar;
            RuntimePipelineDispatcher mixed;
            ASSERT_EQ(RuntimePipelineDispatcher::create(scalar_request, scalar), PERNIX_STATUS_OK);
            ASSERT_EQ(RuntimePipelineDispatcher::create(mixed_request, mixed), PERNIX_STATUS_OK)
                << static_cast<unsigned>(bits) << " bits, " << block_bytes << " bytes";
            EXPECT_EQ(mixed.numerical_backend(), numerical);
            EXPECT_EQ(mixed.integer_backend(), integer);
            EXPECT_EQ(mixed.strategy(), PipelineStrategy::Staged);

            std::vector<u32> raw_values(input.size());
            for (usize index = 0; index < input.size(); ++index) {
                raw_values[index] = static_cast<u32>(validation::quantize_oracle(input[index], FloatT{4}, bits));
            }
            std::vector<u8> expected(block_bytes * blocks, 0xA5U);
            ASSERT_TRUE(validation::pack_raw_values(raw_values, bits, block_bytes, expected));
            std::vector<u8> scalar_actual(block_bytes * blocks, 0xA5U);
            std::vector<u8> actual(block_bytes * blocks, 0xA5U);
            ASSERT_EQ(scalar.compress_blocks(std::span<const FloatT>(input), FloatT{4}, std::span<u8>(scalar_actual), blocks),
                      PERNIX_STATUS_OK);
            ASSERT_EQ(mixed.compress_blocks(std::span<const FloatT>(input), FloatT{4}, std::span<u8>(actual), blocks),
                      PERNIX_STATUS_OK);
            EXPECT_EQ(scalar_actual, expected) << static_cast<unsigned>(bits) << " bits, " << block_bytes << " bytes, Scalar";
            EXPECT_EQ(actual, expected) << static_cast<unsigned>(bits) << " bits, " << block_bytes << " bytes";

            for (const bool sign_values : {false, true}) {
                std::vector<FloatT> expected_values(input.size());
                std::vector<FloatT> actual_values(input.size());
                ASSERT_EQ(scalar.decompress_blocks(std::span<const u8>(expected), FloatT{0.25},
                                                   std::span<FloatT>(expected_values), blocks, sign_values),
                          PERNIX_STATUS_OK);
                ASSERT_EQ(mixed.decompress_blocks(std::span<const u8>(actual), FloatT{0.25},
                                                  std::span<FloatT>(actual_values), blocks, sign_values),
                          PERNIX_STATUS_OK);
                EXPECT_EQ(actual_values, expected_values)
                    << static_cast<unsigned>(bits) << " bits, " << block_bytes << " bytes, signed=" << sign_values;
            }
        }
    }
}

template <typename FloatT>
void check_runtime_pair_rounding_modes(const StageBackend numerical, const StageBackend integer) {
    constexpr u8 bits = 25;
    constexpr u32 block_bytes = 64;
    constexpr u32 blocks = 5;
    constexpr usize values_per_block = detail::elements_per_block(bits, block_bytes);
    constexpr usize values = values_per_block * blocks;
    constexpr std::array modes{FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const int original_rounding = std::fegetround();
    ASSERT_NE(original_rounding, -1);
    struct RestoreRounding {
        int mode;
        ~RestoreRounding() { static_cast<void>(std::fesetround(mode)); }
    } restore{original_rounding};

    RuntimePipelineDispatcher dispatcher;
    ASSERT_EQ(RuntimePipelineDispatcher::create(
                  {bits, block_bytes, numerical, integer, PipelineStrategy::Staged}, dispatcher), PERNIX_STATUS_OK);
    constexpr FloatT inverse_scale = FloatT{2};
    std::vector<FloatT> input(values);
    for (usize index = 0; index < input.size(); ++index) {
        const i32 odd = static_cast<i32>((index * 7U) % 61U) - 30;
        input[index] = static_cast<FloatT>(odd) * FloatT{0.25};
    }

    for (const int mode : modes) {
        ASSERT_EQ(std::fesetround(mode), 0);
        std::vector<u32> raw(values);
        for (usize index = 0; index < input.size(); ++index) {
            raw[index] = static_cast<u32>(validation::quantize_oracle(input[index], inverse_scale, bits));
        }
        std::vector<u8> expected(block_bytes * blocks, 0xA5U);
        ASSERT_TRUE(validation::pack_raw_values(raw, bits, block_bytes, expected));

        std::vector<u8> sequential(block_bytes * blocks, 0xA5U);
        ASSERT_EQ(dispatcher.compress_blocks(std::span<const FloatT>(input), inverse_scale,
                                             std::span<u8>(sequential), blocks), PERNIX_STATUS_OK);
        EXPECT_EQ(sequential, expected) << "rounding mode=" << mode;
        EXPECT_EQ(std::fegetround(), mode);

        execution::OpenMP policy;
        policy.threads = 4;
        policy.min_bytes_per_thread = 0;
        policy.force_parallel = true;
        const bool openmp_available = execution::openmp_available();
        if (openmp_available) {
            std::vector<u8> parallel(block_bytes * blocks, 0xA5U);
            RuntimePipelineReport report;
            ASSERT_EQ(dispatcher.compress_blocks(std::span<const FloatT>(input), inverse_scale,
                                                 std::span<u8>(parallel), blocks, policy, &report), PERNIX_STATUS_OK);
            EXPECT_EQ(parallel, expected) << "rounding mode=" << mode;
            EXPECT_EQ(report.execution.effective, execution::EffectivePolicy::OpenMPExecution);
            EXPECT_EQ(std::fegetround(), mode);
        }

        constexpr FloatT decode_scale = FloatT{0.25};
        for (const bool sign_values : {false, true}) {
            std::vector<FloatT> expected_values(values);
            std::vector<FloatT> sequential_values(values);
            ASSERT_TRUE(validation::dequantize_oracle<FloatT>(expected, bits, block_bytes, blocks, decode_scale,
                                                               sign_values, expected_values));
            ASSERT_EQ(dispatcher.decompress_blocks(std::span<const u8>(expected), decode_scale,
                                                   std::span<FloatT>(sequential_values), blocks, sign_values),
                      PERNIX_STATUS_OK);
            EXPECT_EQ(sequential_values, expected_values)
                << "rounding mode=" << mode << ", signed=" << sign_values;
            EXPECT_EQ(std::fegetround(), mode);

            if (openmp_available) {
                std::vector<FloatT> parallel_values(values);
                RuntimePipelineReport report;
                ASSERT_EQ(dispatcher.decompress_blocks(std::span<const u8>(expected), decode_scale,
                                                       std::span<FloatT>(parallel_values), blocks, sign_values,
                                                       policy, &report), PERNIX_STATUS_OK);
                EXPECT_EQ(parallel_values, expected_values)
                    << "rounding mode=" << mode << ", signed=" << sign_values;
                EXPECT_EQ(report.execution.effective, execution::EffectivePolicy::OpenMPExecution);
                EXPECT_EQ(std::fegetround(), mode);
            }
        }
    }
}
}  // namespace

TEST(RuntimePipelineDispatcherTest, AutomaticRequestResolvesToDocumentedPortableStagedPair) {
    RuntimePipelineDispatcher dispatcher;
    ASSERT_EQ(RuntimePipelineDispatcher::create({8, 128}, dispatcher), PERNIX_STATUS_OK);
    EXPECT_TRUE(dispatcher.configured());
    EXPECT_EQ(dispatcher.numerical_backend(), StageBackend::Scalar);
    EXPECT_EQ(dispatcher.integer_backend(), StageBackend::Scalar);
    EXPECT_EQ(dispatcher.strategy(), PipelineStrategy::Staged);
    EXPECT_EQ(dispatcher.implementation_name(), "generic-staged");

    RuntimePipelineReport report;
    const std::array<f32, 128> input{};
    std::array<u8, 128> output{};
    ASSERT_EQ(dispatcher.compress_blocks(std::span<const f32>(input), f32{2}, std::span<u8>(output), 1, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(report.requested_strategy, PipelineStrategy::Automatic);
    EXPECT_EQ(report.actual_strategy, PipelineStrategy::Staged);
    EXPECT_EQ(report.numerical_backend, StageBackend::Scalar);
    EXPECT_EQ(report.integer_backend, StageBackend::Scalar);
}

TEST(RuntimePipelineDispatcherTest, ExplicitStagePairsMatchScalarAcrossAllWidthsLayoutsAndTypes) {
    const auto [numerical, integer] = choose_stage_pair();
    if (numerical == StageBackend::Scalar && integer == StageBackend::Scalar) {
        GTEST_SKIP() << "no non-scalar runtime stage pair is both compiled and available";
    }
    check_runtime_pair_matches_scalar<f32>(numerical, integer);
    check_runtime_pair_matches_scalar<f64>(numerical, integer);
}

TEST(RuntimePipelineDispatcherTest, StagedCompressionMatchesOracleInEveryRoundingMode) {
    const auto [numerical, integer] = choose_stage_pair();
    check_runtime_pair_rounding_modes<f32>(numerical, integer);
    check_runtime_pair_rounding_modes<f64>(numerical, integer);
}

TEST(RuntimePipelineDispatcherTest, ExplicitAvx512FAndVbmiStagesMatchScalarWhenAvailable) {
    if (!stage_available(StageBackend::X86Avx512F) || !stage_available(StageBackend::X86Avx512VBMI)) {
        GTEST_SKIP() << "AVX-512F/VBMI stage pair is not compiled and runtime-available";
    }
    check_runtime_pair_matches_scalar<f32>(StageBackend::X86Avx512F, StageBackend::X86Avx512VBMI);
    check_runtime_pair_matches_scalar<f64>(StageBackend::X86Avx512F, StageBackend::X86Avx512VBMI);
}

TEST(RuntimePipelineDispatcherTest, ExplicitSve2StageSelectionTracksRuntimeAvailability) {
    RuntimePipelineDispatcher dispatcher;
    ASSERT_EQ(RuntimePipelineDispatcher::create({12, 64}, dispatcher), PERNIX_STATUS_OK);
    const bool available = stage_available(StageBackend::Arm64Sve) && stage_available(StageBackend::Arm64Sve2);
    const auto status = RuntimePipelineDispatcher::create(
        {12, 64, StageBackend::Arm64Sve, StageBackend::Arm64Sve2, PipelineStrategy::Staged}, dispatcher);
    if (available) {
        EXPECT_EQ(status, PERNIX_STATUS_OK);
        EXPECT_EQ(dispatcher.numerical_backend(), StageBackend::Arm64Sve);
        EXPECT_EQ(dispatcher.integer_backend(), StageBackend::Arm64Sve2);
    } else {
        EXPECT_EQ(status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        EXPECT_EQ(dispatcher.numerical_backend(), StageBackend::Scalar);
        EXPECT_EQ(dispatcher.integer_backend(), StageBackend::Scalar);
    }
}

TEST(RuntimePipelineDispatcherTest, ExplicitFusedStrategyReportsOnlyAnActuallyRegisteredFusion) {
    using internal::dispatch_registry::FusionBackend;
    const internal::dispatch_registry::FusionBackendDescriptor* selected = nullptr;
    constexpr std::array preferred{
        FusionBackend::Arm64SveSve2, FusionBackend::Arm64SveSve, FusionBackend::Arm64NeonNeon,
        FusionBackend::X86Avx512FVbmi, FusionBackend::X86Avx2Bmi2, FusionBackend::X86Avx2Avx2};
    for (const auto backend : preferred) {
        const auto* candidate = internal::dispatch_registry::find_fusion_backend(backend);
        if (candidate != nullptr && internal::dispatch_registry::fusion_backend_available(backend)) {
            selected = candidate;
            break;
        }
    }
    if (selected == nullptr) GTEST_SKIP() << "no registered modern fused backend is runtime-available";
    RuntimePipelineDispatcher dispatcher;
    const RuntimePipelineRequest request{12, 128, selected->quantize_backend, selected->pack_backend,
                                         PipelineStrategy::Fused};
    const auto status = RuntimePipelineDispatcher::create(request, dispatcher);
    ASSERT_EQ(status, PERNIX_STATUS_OK);
    EXPECT_EQ(dispatcher.strategy(), PipelineStrategy::Fused);
    EXPECT_EQ(dispatcher.implementation_name(), selected->name);

    constexpr usize values = detail::elements_per_block(12, 128);
    std::array<f32, values> input{};
    std::array<u8, 128> packed{};
    RuntimePipelineReport report;
    ASSERT_EQ(dispatcher.compress_blocks(std::span<const f32>(input), f32{4}, std::span<u8>(packed), 1, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(report.actual_strategy, PipelineStrategy::Fused);
}

TEST(RuntimePipelineDispatcherTest, InvalidAndUnsupportedRequestsRejectWithoutChangingOutputObject) {
    RuntimePipelineDispatcher dispatcher;
    ASSERT_EQ(RuntimePipelineDispatcher::create({5, 64, StageBackend::Scalar, StageBackend::Scalar,
                                                 PipelineStrategy::Staged}, dispatcher), PERNIX_STATUS_OK);
    const auto previous_numerical = dispatcher.numerical_backend();
    EXPECT_EQ(RuntimePipelineDispatcher::create({0, 64, StageBackend::Scalar, StageBackend::Scalar,
                                                  PipelineStrategy::Staged}, dispatcher),
              PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH);
    EXPECT_EQ(dispatcher.numerical_backend(), previous_numerical);
    EXPECT_EQ(RuntimePipelineDispatcher::create({5, 65, StageBackend::Scalar, StageBackend::Scalar,
                                                  PipelineStrategy::Staged}, dispatcher),
              PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE);
    EXPECT_EQ(RuntimePipelineDispatcher::create({5, 64, StageBackend::X86Bmi2, StageBackend::Scalar,
                                                  PipelineStrategy::Staged}, dispatcher),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_EQ(RuntimePipelineDispatcher::create({5, 64, StageBackend::Scalar, StageBackend::Scalar,
                                                  PipelineStrategy::Fused}, dispatcher),
              PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
    EXPECT_EQ(RuntimePipelineDispatcher::create({5, 64, StageBackend::Scalar, StageBackend::Scalar,
                                                  static_cast<PipelineStrategy>(0xFFU)}, dispatcher),
              PERNIX_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(dispatcher.numerical_backend(), previous_numerical);
}

TEST(RuntimePipelineDispatcherTest, UnalignedRuntimeStageSpansPreserveCanariesAndBlockBoundaries) {
    constexpr u8 bits = 13;
    constexpr u32 block_bytes = 64;
    constexpr u32 blocks = 3;
    constexpr usize values_per_block = detail::elements_per_block(bits, block_bytes);
    constexpr usize values = values_per_block * blocks;
    constexpr usize bytes = block_bytes * blocks;
    const auto [numerical, integer] = choose_stage_pair();
    RuntimePipelineDispatcher mixed;
    RuntimePipelineDispatcher scalar;
    ASSERT_EQ(RuntimePipelineDispatcher::create({bits, block_bytes, numerical, integer, PipelineStrategy::Staged}, mixed),
              PERNIX_STATUS_OK);
    ASSERT_EQ(RuntimePipelineDispatcher::create({bits, block_bytes, StageBackend::Scalar, StageBackend::Scalar,
                                                 PipelineStrategy::Staged}, scalar), PERNIX_STATUS_OK);

    std::vector<f32> input_storage(values + 2U, -91.0F);
    std::span<const f32> input(input_storage.data() + 1U, values);
    for (usize index = 0; index < input.size(); ++index) {
        input_storage[index + 1U] = static_cast<f32>(static_cast<i32>(index % 97U) - 48) / 3.0F;
    }
    std::vector<u8> guarded_output(bytes + 18U, 0xA5U);
    std::span<u8> packed(guarded_output.data() + 7U, bytes);
    std::vector<u8> expected(bytes, 0U);
    ASSERT_EQ(scalar.compress_blocks(input, 2.0F, std::span<u8>(expected), blocks), PERNIX_STATUS_OK);
    ASSERT_EQ(mixed.compress_blocks(input, 2.0F, packed, blocks), PERNIX_STATUS_OK);
    EXPECT_TRUE(std::equal(packed.begin(), packed.end(), expected.begin()));
    EXPECT_TRUE(std::all_of(guarded_output.begin(), guarded_output.begin() + 7, [](u8 value) { return value == 0xA5U; }));
    EXPECT_TRUE(std::all_of(guarded_output.begin() + 7 + bytes, guarded_output.end(),
                            [](u8 value) { return value == 0xA5U; }));

    for (const bool sign_values : {false, true}) {
        std::vector<f32> scalar_output(values);
        std::vector<f32> guarded_values(values + 2U, -999.0F);
        std::span<f32> decoded(guarded_values.data() + 1U, values);
        ASSERT_EQ(scalar.decompress_blocks(std::span<const u8>(expected), 0.5F,
                                           std::span<f32>(scalar_output), blocks, sign_values), PERNIX_STATUS_OK);
        ASSERT_EQ(mixed.decompress_blocks(std::span<const u8>(packed), 0.5F, decoded, blocks, sign_values),
                  PERNIX_STATUS_OK);
        EXPECT_EQ(std::vector<f32>(decoded.begin(), decoded.end()), scalar_output);
        EXPECT_EQ(guarded_values.front(), -999.0F);
        EXPECT_EQ(guarded_values.back(), -999.0F);
    }
}

TEST(RuntimePipelineDispatcherTest, ParallelMixedStageExecutionMatchesSequentialOutput) {
    if (!execution::openmp_available()) GTEST_SKIP() << "OpenMP execution is not compiled";
    const auto [numerical, integer] = choose_stage_pair();
    RuntimePipelineDispatcher dispatcher;
    ASSERT_EQ(RuntimePipelineDispatcher::create({17, 256, numerical, integer, PipelineStrategy::Staged}, dispatcher),
              PERNIX_STATUS_OK);
    constexpr u32 blocks = 7;
    constexpr usize values_per_block = detail::elements_per_block(17, 256);
    std::vector<f64> input(values_per_block * blocks);
    for (usize index = 0; index < input.size(); ++index) {
        input[index] = static_cast<f64>(static_cast<i32>(index % 139U) - 69) / 5.0;
    }
    std::vector<u8> sequential(256U * blocks);
    std::vector<u8> parallel(256U * blocks);
    ASSERT_EQ(dispatcher.compress_blocks(std::span<const f64>(input), f64{3}, std::span<u8>(sequential), blocks),
              PERNIX_STATUS_OK);
    execution::OpenMP policy;
    policy.threads = 4;
    policy.min_bytes_per_thread = 0;
    policy.force_parallel = true;
    RuntimePipelineReport report;
    ASSERT_EQ(dispatcher.compress_blocks(std::span<const f64>(input), f64{3}, std::span<u8>(parallel), blocks, policy, &report),
              PERNIX_STATUS_OK);
    EXPECT_EQ(parallel, sequential);
    EXPECT_EQ(report.execution.effective, execution::EffectivePolicy::OpenMPExecution);
    EXPECT_GT(report.execution.actual_threads, 0U);
}
