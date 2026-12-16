#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s <AArch64 Meson build directory>\n' "$0" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build_dir=$(cd "$1" && pwd)
test_binary="$build_dir/tests/pernix-tests"
if [[ ! -x "$test_binary" ]]; then
    printf 'Missing compiled test executable: %s\n' "$test_binary" >&2
    exit 2
fi

cache_dir=${PERNIX_SVE_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/sve-modernization/qemu/vl-matrix}
mkdir -p "$cache_dir"
artifact="$cache_dir/cross-vector-length-reference.bin"
test_hash=$(sha256sum "$test_binary" | awk '{print $1}')
sve_library="$build_dir/src/libpernix.so.0.1.0"
if [[ -f "$sve_library" ]]; then
    library_hash=$(sha256sum "$sve_library" | awk '{print $1}')
    binary_hash=$(printf '%s\n%s\n' "$test_hash" "$library_hash" | sha256sum | awk '{print $1}')
    printf 'SVE test binary: %s\nSHA-256: %s\nSVE shared library: %s\nSHA-256: %s\n' \
        "$test_binary" "$test_hash" "$sve_library" "$library_hash"
else
    binary_hash=$test_hash
    printf 'SVE test binary (statically linked SVE implementation): %s\nSHA-256: %s\n' \
        "$test_binary" "$test_hash"
fi
printf 'Combined test and implementation identity: %s\n' "$binary_hash"

reference_hash=
first_run=true
for vector_bytes in $(seq 16 16 256); do
    cpu="max,sve-default-vector-length=$vector_bytes"
    mode=read
    if [[ "$first_run" == true ]]; then
        mode=write
    fi
    log="$cache_dir/max-vl-${vector_bytes}-bytes.txt"
    if PERNIX_SVE_INTEROP_FILE="$artifact" PERNIX_SVE_INTEROP_MODE="$mode" \
        PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64SveStageTest.*' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    actual=$(sed -n 's/^SVE_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    [[ "$actual" == "$vector_bytes" ]] || {
        printf 'Requested %s bytes but the test process observed %s bytes.\n' "$vector_bytes" "${actual:-missing}" >&2
        exit 1
    }
    interop_hash=$(sed -n 's/^SVE_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ -n "$interop_hash" ]] || {
        printf 'Missing cross-vector-length fingerprint at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    }
    if [[ -z "$reference_hash" ]]; then
        reference_hash=$interop_hash
    elif [[ "$interop_hash" != "$reference_hash" ]]; then
        printf 'Cross-vector-length fingerprint changed at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    fi
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'SVE correctness run at %s bytes skipped tests.\n' "$vector_bytes" >&2
        exit 1
    fi
    first_run=false
done

log="$cache_dir/a64fx-sve-only.txt"
if PERNIX_SVE_INTEROP_FILE="$artifact" PERNIX_SVE_INTEROP_MODE=read PERNIX_QEMU_CPU=a64fx \
    "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64SveStageTest.*' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
actual=$(sed -n 's/^SVE_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
[[ -n "$actual" ]] || {
    printf 'The a64fx run did not report its actual SVE vector length.\n' >&2
    exit 1
}
interop_hash=$(sed -n 's/^SVE_INTEROP_HASH=//p' "$log" | tail -n 1)
[[ "$interop_hash" == "$reference_hash" ]] || {
    printf 'The a64fx cross-vector-length fingerprint differs.\n' >&2
    exit 1
}
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'The a64fx SVE-only correctness run skipped tests.\n' >&2
    exit 1
fi

sve2_cache_dir=${PERNIX_SVE2_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/sve2-modernization/qemu/vl-matrix}
mkdir -p "$sve2_cache_dir"
sve2_list_log="$sve2_cache_dir/gtest-list.txt"
if PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" --gtest_list_tests >"$sve2_list_log" 2>&1 &&
    rg -q '^  RegistryAdvertisesOnlyIndependentIntegerStages$' "$sve2_list_log"; then
    sve2_artifact="$sve2_cache_dir/cross-vector-length-reference.bin"
    sve2_reference_hash=
    first_sve2_run=true
    printf 'SVE2 test binary identity: %s\n' "$binary_hash"
    printf 'SVE2 matrix artifacts: %s\n' "$sve2_cache_dir"

    for vector_bytes in $(seq 16 16 256); do
        cpu="max,sve-default-vector-length=$vector_bytes"
        mode=read
        if [[ "$first_sve2_run" == true ]]; then
            mode=write
        fi
        log="$sve2_cache_dir/max-vl-${vector_bytes}-bytes.txt"
        if PERNIX_SVE2_INTEROP_FILE="$sve2_artifact" PERNIX_SVE2_INTEROP_MODE="$mode" \
            PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
            --gtest_filter='Arm64Sve2StageTest.*' >"$log" 2>&1; then
            cat "$log"
        else
            cat "$log" >&2
            exit 1
        fi
        actual=$(sed -n 's/^SVE2_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
        [[ "$actual" == "$vector_bytes" ]] || {
            printf 'SVE2 requested %s bytes but the test process observed %s bytes.\n' "$vector_bytes" "${actual:-missing}" >&2
            exit 1
        }
        hwcap=$(sed -n 's/^SVE2_HWCAP=//p' "$log" | tail -n 1)
        hwcap2=$(sed -n 's/^SVE2_HWCAP2=//p' "$log" | tail -n 1)
        [[ -n "$hwcap" && -n "$hwcap2" && "$hwcap" != 0 && "$hwcap2" != 0 ]] || {
            printf 'SVE/SVE2 HWCAP metadata is missing at %s bytes.\n' "$vector_bytes" >&2
            exit 1
        }
        rg -q '^SVE2_BACKEND_EXECUTED=arm64-sve2$' "$log" || {
            printf 'SVE2 backend execution was not confirmed at %s bytes.\n' "$vector_bytes" >&2
            exit 1
        }
        interop_hash=$(sed -n 's/^SVE2_INTEROP_HASH=//p' "$log" | tail -n 1)
        [[ -n "$interop_hash" ]] || {
            printf 'Missing SVE2 cross-vector-length fingerprint at %s bytes.\n' "$vector_bytes" >&2
            exit 1
        }
        if [[ -z "$sve2_reference_hash" ]]; then
            sve2_reference_hash=$interop_hash
        elif [[ "$interop_hash" != "$sve2_reference_hash" ]]; then
            printf 'SVE2 cross-vector-length fingerprint changed at %s bytes.\n' "$vector_bytes" >&2
            exit 1
        fi
        if rg -q '\[  SKIPPED \]' "$log"; then
            printf 'SVE2 correctness run at %s bytes skipped tests.\n' "$vector_bytes" >&2
            exit 1
        fi
        printf 'SVE2 requested_vl=%s actual_vl=%s cpu=%s HWCAP=%s HWCAP2=%s interop_hash=%s\n' \
            "$vector_bytes" "$actual" "$cpu" "$hwcap" "$hwcap2" "$interop_hash"
        first_sve2_run=false
    done

    log="$sve2_cache_dir/sve-pack-to-sve2-unpack-vl-256.txt"
    if PERNIX_SVE2_INTEROP_FILE="$artifact" PERNIX_SVE2_INTEROP_MODE=read \
        PERNIX_QEMU_CPU=max,sve-default-vector-length=256 \
        "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64Sve2StageTest.ReportsExecutingThreadsVectorLengthAndLinuxCapabilities:Arm64Sve2StageTest.CrossVectorLengthArtifactsMatchAndDecode' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    actual=$(sed -n 's/^SVE2_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    interop_hash=$(sed -n 's/^SVE2_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ "$actual" == 256 && "$interop_hash" == "$sve2_reference_hash" ]] || {
        printf 'SVE bytes from the 16-byte run did not interoperate with SVE2 at 256 bytes.\n' >&2
        exit 1
    }
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'SVE-to-SVE2 cross-vector-length validation skipped a test.\n' >&2
        exit 1
    fi
    printf 'Cross-backend SVE pack (16-byte VL) -> SVE2 unpack (256-byte VL) passed.\n'

    log="$cache_dir/sve2-pack-to-sve-unpack-a64fx.txt"
    if PERNIX_SVE_INTEROP_FILE="$sve2_artifact" PERNIX_SVE_INTEROP_MODE=read PERNIX_QEMU_CPU=a64fx \
        "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64SveStageTest.ReportsTheExecutingThreadsVectorLength:Arm64SveStageTest.CrossVectorLengthArtifactsMatchAndDecode' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    actual=$(sed -n 's/^SVE_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    interop_hash=$(sed -n 's/^SVE_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ -n "$actual" && "$actual" != 16 && "$interop_hash" == "$sve2_reference_hash" ]] || {
        printf 'SVE2 bytes from the 16-byte run did not interoperate with SVE at %s bytes.\n' "${actual:-missing}" >&2
        exit 1
    }
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'SVE2-to-SVE cross-vector-length validation skipped a test.\n' >&2
        exit 1
    fi
    printf 'Cross-backend SVE2 pack (16-byte VL) -> SVE unpack (%s-byte VL) passed.\n' "$actual"

    log="$sve2_cache_dir/a64fx-sve-only.txt"
    if PERNIX_QEMU_CPU=a64fx "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64Sve2DispatchTest.UnsupportedSVE2OperationsAreRejectedWithoutWritingOutput' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'The a64fx profile unexpectedly executed or skipped the SVE2 rejection test.\n' >&2
        exit 1
    fi
else
    printf 'SVE2 stages are not compiled in %s; skipping the SVE2 vector-length matrix.\n' "$test_binary"
fi

fusion_cache_dir=${PERNIX_ARM_FUSION_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/cpu-arm-fusion-execution/qemu/vl-matrix}
mkdir -p "$fusion_cache_dir"
fusion_artifact="$fusion_cache_dir/cross-vector-length-reference.bin"
fusion_reference_hash=
first_fusion_run=true
printf 'ARM fusion test and implementation identity: %s\n' "$binary_hash"
printf 'ARM fusion matrix artifacts: %s\n' "$fusion_cache_dir"
for vector_bytes in $(seq 16 16 256); do
    cpu="max,sve-default-vector-length=$vector_bytes"
    mode=read
    if [[ "$first_fusion_run" == true ]]; then
        mode=write
    fi
    log="$fusion_cache_dir/max-vl-${vector_bytes}-bytes.txt"
    if PERNIX_ARM_FUSION_INTEROP_FILE="$fusion_artifact" PERNIX_ARM_FUSION_INTEROP_MODE="$mode" \
        PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64FusionTest.*-Arm64FusionTest.WorkerThreadsUseTheirOwnVectorLengths' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    actual=$(sed -n 's/^ARM_FUSION_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    [[ "$actual" == "$vector_bytes" ]] || {
        printf 'ARM fusion requested %s bytes but observed %s bytes.\n' "$vector_bytes" "${actual:-missing}" >&2
        exit 1
    }
    interop_hash=$(sed -n 's/^ARM_FUSION_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ -n "$interop_hash" ]] || {
        printf 'Missing ARM fusion serialization fingerprint at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    }
    if [[ -z "$fusion_reference_hash" ]]; then
        fusion_reference_hash=$interop_hash
    elif [[ "$interop_hash" != "$fusion_reference_hash" ]]; then
        printf 'ARM fusion serialization changed at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    fi
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'ARM fusion correctness at %s bytes skipped tests.\n' "$vector_bytes" >&2
        exit 1
    fi
    first_fusion_run=false
done

run_fusion_interop_case() {
    local vector_bytes=$1
    local artifact_path=$2
    local mode=$3
    local label=$4
    local log="$fusion_cache_dir/$label.txt"
    local cpu="max,sve-default-vector-length=$vector_bytes"
    if PERNIX_ARM_FUSION_INTEROP_FILE="$artifact_path" PERNIX_ARM_FUSION_INTEROP_MODE="$mode" \
        PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64FusionTest.CrossVectorLengthArtifactsMatchAndDecode' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    local actual interop_hash
    actual=$(sed -n 's/^ARM_FUSION_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    interop_hash=$(sed -n 's/^ARM_FUSION_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ "$actual" == "$vector_bytes" && "$interop_hash" == "$fusion_reference_hash" ]] || {
        printf 'ARM fusion cross-vector case %s failed at %s bytes.\n' "$label" "$vector_bytes" >&2
        exit 1
    }
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'ARM fusion cross-vector case %s skipped a test.\n' "$label" >&2
        exit 1
    fi
}

run_fusion_interop_case 256 "$fusion_cache_dir/vl256-reference.bin" write vl256-compress
run_fusion_interop_case 16 "$fusion_cache_dir/vl256-reference.bin" read vl256-to-vl16-decode
run_fusion_interop_case 48 "$fusion_cache_dir/vl48-reference.bin" write vl48-compress
run_fusion_interop_case 144 "$fusion_cache_dir/vl48-reference.bin" read vl48-to-vl144-decode

log="$fusion_cache_dir/worker-local-vl-16-and-48.txt"
if PERNIX_QEMU_CPU=max,sve-default-vector-length=48 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64FusionTest.WorkerThreadsUseTheirOwnVectorLengths' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'Worker-local SVE vector-length validation was unavailable in this QEMU environment.\n'
else
    rg -q '^ARM_FUSION_WORKER_VL_BYTES=' "$log" || {
        printf 'Worker-local SVE fusion test did not report its vector lengths.\n' >&2
        exit 1
    }
fi

log="$fusion_cache_dir/cortex-a72-unsupported-fusion.txt"
if PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64FusionTest.UnsupportedFusedRequestsPreserveOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'NEON-only fusion capability checks unexpectedly skipped.\n' >&2
    exit 1
fi

log="$fusion_cache_dir/a64fx-sve-only-unsupported-sve2-fusion.txt"
if PERNIX_QEMU_CPU=a64fx "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64FusionTest.UnsupportedFusedRequestsPreserveOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'SVE-only fusion capability checks unexpectedly skipped.\n' >&2
    exit 1
fi

log="$fusion_cache_dir/cortex-a72-neon-fusion.txt"
if PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64FusionTest.NeonMatchesOracleAcrossWidthsBlocksTypesAndSignModes:Arm64FusionTest.NeonPipelineReportsFusionAndPreservesStagedExecution:Arm64FusionTest.UnsupportedFusedRequestsPreserveOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'NEON-only fusion execution unexpectedly skipped tests.\n' >&2
    exit 1
fi

log="$fusion_cache_dir/a64fx-baseline-sve-fusion.txt"
if PERNIX_QEMU_CPU=a64fx "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64FusionTest.SveMatchesOracleAcrossWidthsBlocksTypesAndSignModes:Arm64FusionTest.SvePipelineReportsFusionAndPreservesStagedExecution:Arm64FusionTest.UnsupportedFusedRequestsPreserveOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'SVE-only fusion execution unexpectedly skipped tests.\n' >&2
    exit 1
fi

log="$cache_dir/cortex-a72-no-sve.txt"
if PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64SveDispatchTest.UnsupportedSVEOperationsAreRejectedWithoutWritingOutput:Arm64Sve2DispatchTest.UnsupportedSVE2OperationsAreRejectedWithoutWritingOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi

printf 'Same-binary multi-VL validation passed. Artifact: %s\n' "$artifact"
