project_include = include_directories('../include')
common_cpp_args = []
common_c_args = []

if cpp_compiler.get_id() == 'msvc'
  common_cpp_args += cpp_compiler.get_supported_arguments(['/W4', '/permissive-'])
  common_c_args += c_compiler.get_supported_arguments(['/W4'])
else
  common_cpp_args += cpp_compiler.get_supported_arguments([
    '-Wall', '-Wextra', '-Wpedantic', '-Wshadow', '-Wfloat-equal', '-Wold-style-cast', '-Wconversion', '-fstrict-aliasing',
  ])
  common_c_args += c_compiler.get_supported_arguments(['-Wall', '-Wextra', '-Wpedantic'])
  if cpp_compiler.get_id() == 'gcc'
    common_cpp_args += cpp_compiler.get_supported_arguments(['-Wno-ignored-attributes'])
  endif
endif

if get_option('profiling')
  common_cpp_args += cpp_compiler.get_supported_arguments(['-fno-omit-frame-pointer'])
  common_c_args += c_compiler.get_supported_arguments(['-fno-omit-frame-pointer'])
endif

backend_targets = []
backend_definitions = []
backend_dependencies = []
core_sources = files('pernix.cpp', 'dispatch/select.cpp', 'execution.cpp', 'runtime_stage_dispatch.cpp')

stdpar_enabled = false
if not get_option('stdpar').disabled()
  if cpp_compiler.has_header('execution')
    stdpar_enabled = true
  elif get_option('stdpar').enabled()
    error('stdpar=enabled requires a C++ standard library with <execution>')
  endif
endif

subdir('cpu/scalar')
if host_arch == 'x86_64'
  subdir('cpu/x86_64')
  core_sources += files('cpu/x86_64/features.cpp')
elif host_arch in ['aarch64', 'arm64']
  subdir('cpu/arm64')
  core_sources += files('cpu/arm64/features.cpp')
else
  core_sources += files('cpu/scalar/features.cpp')
endif
core_sources += files('fusion_dispatch.cpp')

if cuda_enabled
  subdir('cuda')
endif

library_compile_args = common_cpp_args + ['-DPERNIX_BUILD_LIB=1'] + backend_definitions
if openmp_enabled
  library_compile_args += ['-DPERNIX_BUILD_OPENMP_EXECUTOR=1']
endif
if get_option('default_library') == 'shared'
  library_compile_args += ['-DPERNIX_SHARED=1']
endif

pernix_lib = library(
  'pernix',
  core_sources,
  include_directories: project_include,
  cpp_args: library_compile_args,
  c_args: common_c_args,
  link_whole: backend_targets,
  dependencies: backend_dependencies + openmp_dependencies,
  version: meson.project_version(),
  soversion: '1',
  install: get_option('install'),
)

compiled_definitions = ['-DPERNIX_USE_COMPILED_LIB=1']
if get_option('default_library') == 'shared'
  compiled_definitions += ['-DPERNIX_SHARED=1']
endif

pernix_dep = declare_dependency(
  include_directories: project_include,
  link_with: pernix_lib,
  dependencies: backend_dependencies + openmp_dependencies,
  # Propagate availability metadata without propagating ISA compiler flags. Consumers can inspect
  # the same backend registry as the library while compiling for the baseline architecture.
  compile_args: compiled_definitions + backend_definitions,
)

header_only_args = []
header_only_dependencies = []
cpp20_flag = cpp_compiler.get_id() == 'msvc' ? '/std:c++20' : '-std=c++20'
header_only_args += cpp_compiler.get_supported_arguments([cpp20_flag])
if stdpar_enabled
  header_only_args += ['-DPERNIX_BUILD_FALLBACK_STDPAR=1']
  tbb_dep = dependency('tbb', required: false)
  if tbb_dep.found()
    header_only_dependencies += [tbb_dep]
  endif
endif

pernix_header_only_dep = declare_dependency(
  include_directories: project_include,
  compile_args: header_only_args,
  dependencies: header_only_dependencies,
)

if openmp_enabled
  pernix_header_only_openmp_dep = declare_dependency(
    include_directories: project_include,
    compile_args: header_only_args + ['-DPERNIX_HEADER_ONLY_OPENMP=1'],
    dependencies: header_only_dependencies + openmp_dependencies,
  )
endif

if get_option('install')
  install_subdir('../include/pernix', install_dir: get_option('includedir'))

  pkgconfig = import('pkgconfig')
  static_package_dependencies = []
  cxx_runtime = cpp_compiler.find_library('stdc++', required: false)
  if cxx_runtime.found()
    static_package_dependencies += [cxx_runtime]
  endif
  math_library = c_compiler.find_library('m', required: false)
  if math_library.found()
    static_package_dependencies += [math_library]
  endif
  pkgconfig.generate(
    pernix_lib,
    name: 'pernix',
    filebase: 'pernix',
    description: 'PERNIX floating-point block compression library',
    version: meson.project_version(),
    libraries_private: static_package_dependencies + openmp_dependencies,
    extra_cflags: compiled_definitions + backend_definitions,
  )
  pkgconfig.generate(
    name: 'pernix-header-only',
    filebase: 'pernix-header-only',
    description: 'PERNIX header-only C++ API',
    version: meson.project_version(),
    extra_cflags: header_only_args,
  )
  if openmp_enabled
    pkgconfig.generate(
      name: 'pernix-header-only-openmp',
      filebase: 'pernix-header-only-openmp',
      description: 'PERNIX header-only C++ API with OpenMP execution',
      version: meson.project_version(),
      libraries: openmp_dependencies,
      extra_cflags: header_only_args + ['-DPERNIX_HEADER_ONLY_OPENMP=1'],
    )
  endif
endif
