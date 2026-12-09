arm_parent_option = get_option('arm64')
if arm_parent_option.enabled() and host_arch not in ['aarch64', 'arm64']
  error('arm64=enabled requires an AArch64 target')
endif
arm_enabled = host_arch in ['aarch64', 'arm64'] and not arm_parent_option.disabled()

if not arm_enabled
  foreach option_name : ['arm64_neon', 'arm64_sve2']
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
endif

sve2_option = get_option('arm64_sve2')
sve2_flag = '-march=armv8.2-a+sve2'
sve2_supported = cpp_compiler.has_argument(sve2_flag)
if sve2_option.enabled() and not sve2_supported
  error('arm64_sve2=enabled but the C++ compiler does not support ' + sve2_flag)
endif
sve2_enabled = not sve2_option.disabled() and sve2_supported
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
endif
