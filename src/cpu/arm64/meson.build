arm_parent_option = get_option('arm64')
if arm_parent_option.enabled() and host_arch not in ['aarch64', 'arm64']
  error('arm64=enabled requires an AArch64 target')
endif
arm_enabled = host_arch in ['aarch64', 'arm64'] and not arm_parent_option.disabled()

if not arm_enabled
  backend_definitions += ['-DPERNIX_DISABLE_ARM64_NEON=1', '-DPERNIX_DISABLE_ARM64_SVE=1', '-DPERNIX_DISABLE_ARM64_SVE2=1']
  foreach option_name : ['arm64_neon', 'arm64_sve', 'arm64_sve2']
    if get_option(option_name).enabled()
      error(option_name + '=enabled requires arm64=enabled on an AArch64 target')
    endif
  endforeach
  subdir_done()
endif

neon_option = get_option('arm64_neon')
if neon_option.enabled() or (neon_option.auto() and arm_enabled)
  neon_target = static_library(
    '_pernix_arm64_neon',
    files('neon/compression.cpp', 'neon/decompression.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1', '-DPERNIX_BUILD_ARM64_NEON=1'],
    pic: true,
    install: false,
  )
  backend_targets += [neon_target]
  backend_definitions += ['-DPERNIX_BUILD_ARM64_NEON=1']
  compiled_backends += ['arm64-neon']

  neon_stage_flag = '-march=armv8-a+simd'
  neon_stage_supported = cpp_compiler.has_multi_arguments([neon_stage_flag, '-ffp-contract=off', '-frounding-math'])
  if not neon_stage_supported
    if neon_option.enabled()
      error('arm64_neon=enabled but the C++ compiler lacks baseline NEON or rounding-sensitive floating-point flags')
    endif
    message('The legacy NEON codec is enabled, but independent NEON stages are not supported by this compiler')
  else
    neon_stage_cpp_args = common_cpp_args + [
      '-DPERNIX_BUILD_ARM64_NEON_STAGES=1', '-DPERNIX_BUILD_ARM64_NEON_STAGE_OBJECT=1', neon_stage_flag,
      '-ffp-contract=off', '-frounding-math', '-fno-lto',
    ]
    if get_option('default_library') != 'static'
      neon_stage_cpp_args += ['-DPERNIX_SHARED=1']
    endif
    neon_stage_target = static_library(
      '_pernix_arm64_neon_stages',
      files('neon/quantization.cpp', 'neon/dequantization.cpp', 'neon/packing.cpp', 'neon/unpacking.cpp'),
      include_directories: project_include,
      cpp_args: neon_stage_cpp_args,
      pic: true,
      install: false,
    )
    backend_targets += [neon_stage_target]
    backend_definitions += ['-DPERNIX_BUILD_ARM64_NEON_STAGES=1']
    compiled_backends += ['arm64-neon-stages']

    neon_fusion_target = static_library(
      '_pernix_arm64_neon_fusion',
      files('neon/fusion.cpp'),
      include_directories: project_include,
      cpp_args: common_cpp_args + [
        '-DPERNIX_BUILD_ARM64_NEON_FUSION_OBJECT=1', '-march=armv8-a+simd',
        '-ffp-contract=off', '-frounding-math', '-fno-lto',
      ],
      pic: true,
      install: false,
    )
    backend_targets += [neon_fusion_target]
    backend_definitions += ['-DPERNIX_BUILD_ARM64_NEON_FUSION=1']
    compiled_backends += ['arm64-neon-fusion']
  endif
else
  backend_definitions += ['-DPERNIX_DISABLE_ARM64_NEON=1']
endif

sve_option = get_option('arm64_sve')
sve_autovectorization_flags = []
if cpp_compiler.get_id() == 'clang'
  sve_autovectorization_flags = ['-fno-vectorize', '-fno-slp-vectorize']
elif cpp_compiler.get_id() == 'gcc'
  sve_autovectorization_flags = ['-fno-tree-vectorize']
endif
sve_flags = ['-march=armv8-a+sve', '-msve-vector-bits=scalable', '-ffp-contract=off', '-frounding-math'] + sve_autovectorization_flags
sve_supported = cpp_compiler.has_multi_arguments(sve_flags)
if sve_option.enabled() and not sve_supported
  error('arm64_sve=enabled but the C++ compiler lacks baseline SVE or rounding-sensitive floating-point flags')
endif
sve_enabled = not sve_option.disabled() and sve_supported
if sve_enabled
  sve_stage_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_ARM64_SVE_STAGES=1', '-DPERNIX_BUILD_ARM64_SVE_STAGE_OBJECT=1',
    '-march=armv8-a+sve', '-msve-vector-bits=scalable', '-ffp-contract=off', '-frounding-math', '-fno-lto',
  ] + sve_autovectorization_flags
  if get_option('default_library') != 'static'
    sve_stage_cpp_args += ['-DPERNIX_SHARED=1']
  endif
  sve_stage_target = static_library(
    '_pernix_arm64_sve_stages',
    files('sve/quantization.cpp', 'sve/dequantization.cpp', 'sve/packing.cpp', 'sve/unpacking.cpp'),
    include_directories: project_include,
    cpp_args: sve_stage_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [sve_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_ARM64_SVE_STAGES=1']
  compiled_backends += ['arm64-sve-stages']

  sve_fusion_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_ARM64_SVE_FUSION_OBJECT=1', '-march=armv8-a+sve',
    '-msve-vector-bits=scalable', '-ffp-contract=off', '-frounding-math', '-fno-lto',
  ] + sve_autovectorization_flags
  sve_fusion_target = static_library(
    '_pernix_arm64_sve_fusion',
    files('sve/fusion.cpp'),
    include_directories: project_include,
    cpp_args: sve_fusion_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [sve_fusion_target]
  backend_definitions += ['-DPERNIX_BUILD_ARM64_SVE_FUSION=1']
  compiled_backends += ['arm64-sve-fusion']
else
  backend_definitions += ['-DPERNIX_DISABLE_ARM64_SVE=1']
endif

sve2_option = get_option('arm64_sve2')
sve2_flag = '-march=armv8.2-a+sve2'
sve2_supported = cpp_compiler.has_argument(sve2_flag)
sve2_stage_flag = '-march=armv8-a+sve2'
sve2_stage_autovectorization_flags = []
if cpp_compiler.get_id() == 'gcc'
  sve2_stage_autovectorization_flags = ['-fno-tree-vectorize']
elif cpp_compiler.get_id() == 'clang'
  sve2_stage_autovectorization_flags = ['-fno-vectorize', '-fno-slp-vectorize']
endif
sve2_stage_flags = [sve2_stage_flag, '-msve-vector-bits=scalable'] + sve2_stage_autovectorization_flags
sve2_stage_supported = cpp_compiler.has_multi_arguments(sve2_stage_flags)
if sve2_option.enabled() and (not sve2_supported or not sve2_stage_supported)
  error('arm64_sve2=enabled but the C++ compiler lacks the legacy SVE2 target flags or baseline scalable SVE2 stage flags')
endif
sve2_enabled = not sve2_option.disabled() and sve2_supported and sve2_stage_supported
if sve2_enabled
  sve2_target = static_library(
    '_pernix_arm64_sve2',
    files('sve2/compression.cpp', 'sve2/decompression.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1', '-DPERNIX_BUILD_ARM64_SVE2=1', sve2_flag],
    pic: true,
    install: false,
  )
  backend_targets += [sve2_target]
  backend_definitions += ['-DPERNIX_BUILD_ARM64_SVE2=1']
  compiled_backends += ['arm64-sve2']

  sve2_stage_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_ARM64_SVE2_STAGES=1', '-DPERNIX_BUILD_ARM64_SVE2_STAGE_OBJECT=1',
    sve2_stage_flag, '-msve-vector-bits=scalable', '-fno-lto',
  ] + sve2_stage_autovectorization_flags
  if get_option('default_library') != 'static'
    sve2_stage_cpp_args += ['-DPERNIX_SHARED=1']
  endif
  sve2_stage_target = static_library(
    '_pernix_arm64_sve2_stages',
    files('sve2/packing.cpp', 'sve2/unpacking.cpp'),
    include_directories: project_include,
    cpp_args: sve2_stage_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [sve2_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_ARM64_SVE2_STAGES=1']
  compiled_backends += ['arm64-sve2-stages']

  if sve_enabled
    sve_sve2_fusion_cpp_args = common_cpp_args + [
      '-DPERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT=1', sve2_stage_flag,
      '-msve-vector-bits=scalable', '-ffp-contract=off', '-frounding-math', '-fno-lto',
    ] + sve2_stage_autovectorization_flags
    sve_sve2_fusion_target = static_library(
      '_pernix_arm64_sve_sve2_fusion',
      files('sve/fusion.cpp'),
      include_directories: project_include,
      cpp_args: sve_sve2_fusion_cpp_args,
      pic: true,
      install: false,
    )
    backend_targets += [sve_sve2_fusion_target]
    backend_definitions += ['-DPERNIX_BUILD_ARM64_SVE_SVE2_FUSION=1']
    compiled_backends += ['arm64-sve-sve2-fusion']
  else
    backend_definitions += ['-DPERNIX_DISABLE_ARM64_SVE_SVE2_FUSION=1']
  endif
else
  backend_definitions += ['-DPERNIX_DISABLE_ARM64_SVE2=1']
endif
