x86_parent_option = get_option('x86_64')
if x86_parent_option.enabled() and host_arch != 'x86_64'
  error('x86_64=enabled requires an x86-64 target')
endif
x86_enabled = host_arch == 'x86_64' and not x86_parent_option.disabled()

if not x86_enabled
  foreach option_name : ['x86_avx2', 'x86_bmi2', 'x86_avx512f', 'x86_avx512_vbmi']
    if get_option(option_name).enabled()
      error(option_name + '=enabled requires x86_64=enabled on an x86-64 target')
    endif
  endforeach
endif

if not x86_enabled
  subdir_done()
endif

avx512f_option = get_option('x86_avx512f')
avx512f_flag = '-mavx512f'
avx512f_supported = cpp_compiler.get_id() != 'msvc' and cpp_compiler.has_argument(avx512f_flag)
if avx512f_option.enabled() and not avx512f_supported
  error('x86_avx512f=enabled but the C++ compiler does not support ' + avx512f_flag)
endif
avx512f_enabled = not avx512f_option.disabled() and avx512f_supported
if avx512f_enabled
  avx512f_stage_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_X86_AVX512F_STAGES=1', '-DPERNIX_BUILD_X86_AVX512F_STAGE_OBJECT=1', avx512f_flag,
    '-ffp-contract=off', '-fno-lto',
  ]
  if get_option('default_library') != 'static'
    avx512f_stage_cpp_args += ['-DPERNIX_SHARED=1']
  endif
  avx512f_stage_target = static_library(
    '_pernix_x86_avx512f_stages',
    files('avx512f/stage.cpp'),
    include_directories: project_include,
    cpp_args: avx512f_stage_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx512f_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX512F_STAGES=1']
  compiled_backends += ['x86-avx512f-stage']
endif

avx2_option = get_option('x86_avx2')
avx2_flag = cpp_compiler.get_id() == 'msvc' ? '/arch:AVX2' : '-mavx2'
avx2_supported = cpp_compiler.has_argument(avx2_flag)
if avx2_option.enabled() and not avx2_supported
  error('x86_avx2=enabled but the C++ compiler does not support ' + avx2_flag)
endif
avx2_enabled = not avx2_option.disabled() and avx2_supported
if avx2_enabled
  avx2_target = static_library(
    '_pernix_x86_avx2',
    files('avx2/avx2_compression.cpp', 'avx2/avx2_decompression.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1', '-DPERNIX_BUILD_X86_AVX2=1', avx2_flag],
    pic: true,
    install: false,
  )
  backend_targets += [avx2_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX2=1']
  compiled_backends += ['x86-avx2']

  avx2_stage_fp_args = cpp_compiler.get_id() == 'msvc' ? ['/fp:strict'] : ['-ffp-contract=off', '-fno-lto']
  avx2_fusion_fp_args = cpp_compiler.get_id() == 'msvc' ? ['/fp:strict'] : ['-ffp-contract=off', '-fno-lto']
  avx2_stage_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_X86_AVX2_STAGES=1', '-DPERNIX_BUILD_X86_AVX2_STAGE_OBJECT=1', avx2_flag,
  ] + avx2_stage_fp_args
  if get_option('default_library') != 'static'
    avx2_stage_cpp_args += ['-DPERNIX_SHARED=1']
  endif
  avx2_stage_target = static_library(
    '_pernix_x86_avx2_stages',
    files('avx2/stage.cpp', 'avx2/packing.cpp', 'avx2/unpacking.cpp'),
    include_directories: project_include,
    cpp_args: avx2_stage_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx2_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX2_STAGES=1']
  compiled_backends += ['x86-avx2-stage']

  avx2_fusion_target = static_library(
    '_pernix_x86_avx2_fusion',
    files('fusion/avx2_avx2.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_X86_AVX2_FUSION_OBJECT=1', avx2_flag] + avx2_fusion_fp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx2_fusion_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX2_FUSION=1']
  compiled_backends += ['x86-avx2-avx2-fusion']
endif

bmi2_option = get_option('x86_bmi2')
bmi2_stage_flag = cpp_compiler.get_id() == 'msvc' ? [] : ['-mbmi2']
bmi2_stage_supported = false
if cpp_compiler.get_id() == 'msvc'
  bmi2_stage_supported = cpp_compiler.has_header_symbol('immintrin.h', '_pext_u64')
else
  bmi2_stage_supported = cpp_compiler.has_multi_arguments(bmi2_stage_flag)
endif
if bmi2_option.enabled() and not bmi2_stage_supported
  error('x86_bmi2=enabled but the C++ compiler does not support BMI2 intrinsics independently of AVX2')
endif
bmi2_stage_enabled = not bmi2_option.disabled() and bmi2_stage_supported
if bmi2_stage_enabled
  bmi2_stage_target = static_library(
    '_pernix_x86_bmi2_stages',
    files('bmi2/stage.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_X86_BMI2_STAGES=1'] + bmi2_stage_flag,
    pic: true,
    install: false,
  )
  backend_targets += [bmi2_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_BMI2_STAGES=1']
  compiled_backends += ['x86-bmi2-stage']
endif

if avx2_enabled and bmi2_stage_enabled
  avx2_bmi2_fusion_flags = cpp_compiler.get_id() == 'msvc' ? ['/arch:AVX2'] : ['-mavx2', '-mbmi2']
  avx2_bmi2_fusion_fp_args = cpp_compiler.get_id() == 'msvc' ? ['/fp:strict'] : ['-ffp-contract=off', '-fno-lto']
  avx2_bmi2_fusion_target = static_library(
    '_pernix_x86_avx2_bmi2_fusion',
    files('fusion/avx2_bmi2.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_X86_AVX2_BMI2_FUSION_OBJECT=1'] + avx2_bmi2_fusion_flags +
      avx2_bmi2_fusion_fp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx2_bmi2_fusion_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX2_BMI2_FUSION=1']
  compiled_backends += ['x86-avx2-bmi2-fusion']
endif

bmi2_flags = cpp_compiler.get_id() == 'msvc' ? ['/arch:AVX2'] : ['-mavx2', '-mbmi2']
bmi2_supported = cpp_compiler.has_multi_arguments(bmi2_flags)
if bmi2_option.enabled() and avx2_enabled and not bmi2_supported
  error('x86_bmi2=enabled but the C++ compiler does not support the required AVX2 and BMI2 flags')
endif
bmi2_enabled = avx2_enabled and not bmi2_option.disabled() and bmi2_supported
if bmi2_enabled
  bmi2_target = static_library(
    '_pernix_x86_bmi2',
    files('bmi2/bmi2_compression.cpp', 'bmi2/bmi2_decompression.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1', '-DPERNIX_BUILD_X86_BMI2=1'] + bmi2_flags,
    pic: true,
    install: false,
  )
  backend_targets += [bmi2_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_BMI2=1']
  compiled_backends += ['x86-bmi2']
endif

avx512_option = get_option('x86_avx512_vbmi')
avx512_flags = cpp_compiler.get_id() == 'msvc' ? ['/arch:AVX512'] : [
  '-mavx512f', '-mavx512dq', '-mavx512bw', '-mavx512vl', '-mavx512vbmi',
]
avx512_supported = cpp_compiler.has_multi_arguments(avx512_flags)

# Keep the independent packing/unpacking stage in a separate object with only
# the ISA features used by its kernels. Explicitly disable AVX-512VL so
# compiler-generated masked helpers cannot raise the runtime requirements.
# The vector kernels use explicit intrinsics; disable compiler auto-vectorizing
# scalar tails so those paths cannot acquire unrelated AVX2 instructions.
# The legacy fused codec above retains its historical DQ/VL requirements.
avx512_stage_flags = cpp_compiler.get_id() == 'msvc' ? [] : [
  '-mavx512f', '-mavx512bw', '-mavx512vbmi', '-mno-avx512vl',
]
if cpp_compiler.get_id() == 'clang'
  avx512_stage_vector_flags = ['-fno-vectorize', '-fno-slp-vectorize']
elif cpp_compiler.get_id() == 'gcc'
  avx512_stage_vector_flags = ['-fno-tree-vectorize', '-fno-tree-slp-vectorize']
else
  avx512_stage_vector_flags = []
endif
avx512_stage_supported = cpp_compiler.get_id() != 'msvc' and cpp_compiler.has_multi_arguments(avx512_stage_flags)
avx512_enabled = not avx512_option.disabled() and avx512_supported
avx512_stage_enabled = not avx512_option.disabled() and avx512_stage_supported
if avx512_option.enabled() and not avx512_enabled and not avx512_stage_enabled
  error('x86_avx512_vbmi=enabled but the C++ compiler supports neither the legacy codec nor the independent F+BW+VBMI stages')
endif

if avx512_enabled
  avx512_target = static_library(
    '_pernix_x86_avx512_vbmi',
    files('avx512vbmi/avx512vbmi_compression.cpp', 'avx512vbmi/avx512vbmi_decompression.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1', '-DPERNIX_BUILD_X86_AVX512_VBMI=1'] + avx512_flags,
    pic: true,
    install: false,
  )
  backend_targets += [avx512_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX512_VBMI=1']
  compiled_backends += ['x86-avx512-vbmi']
elif avx512_stage_enabled
  message('The legacy AVX-512VBMI codec needs DQ/VL, so only independent F+BW+VBMI stages are compiled')
endif

if avx512_stage_enabled
  avx512_stage_cpp_args = common_cpp_args + [
    '-DPERNIX_BUILD_X86_AVX512VBMI_STAGES=1', '-DPERNIX_BUILD_X86_AVX512VBMI_STAGE_OBJECT=1',
  ] + avx512_stage_flags + avx512_stage_vector_flags + ['-fno-lto']
  if get_option('default_library') != 'static'
    avx512_stage_cpp_args += ['-DPERNIX_SHARED=1']
  endif
  avx512_stage_target = static_library(
    '_pernix_x86_avx512vbmi_stages',
    files('avx512vbmi/packing.cpp', 'avx512vbmi/unpacking.cpp'),
    include_directories: project_include,
    cpp_args: avx512_stage_cpp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx512_stage_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX512VBMI_STAGES=1']
  compiled_backends += ['x86-avx512vbmi-stage']
endif

if avx512f_enabled and avx512_stage_enabled
  avx512_fusion_fp_args = cpp_compiler.get_id() == 'msvc' ? ['/fp:strict'] : ['-ffp-contract=off', '-fno-lto']
  avx512_fusion_target = static_library(
    '_pernix_x86_avx512f_vbmi_fusion',
    files('fusion/avx512f_vbmi.cpp'),
    include_directories: project_include,
    cpp_args: common_cpp_args + ['-DPERNIX_BUILD_X86_AVX512_F_VBMI_FUSION_OBJECT=1'] +
      avx512_stage_flags + avx512_stage_vector_flags + avx512_fusion_fp_args,
    pic: true,
    install: false,
  )
  backend_targets += [avx512_fusion_target]
  backend_definitions += ['-DPERNIX_BUILD_X86_AVX512_F_VBMI_FUSION=1']
  compiled_backends += ['x86-avx512f-vbmi-fusion']
endif
