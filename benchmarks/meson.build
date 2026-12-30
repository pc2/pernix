benchmark_dep = dependency(
  'benchmark',
  required: get_option('benchmarks'),
  fallback: ['google-benchmark', 'google_benchmark_dep'],
  default_options: ['tests=disabled'],
)

if not benchmark_dep.found()
  message('Google Benchmark was not found; benchmark targets are disabled because benchmarks=auto')
  subdir_done()
endif

git_commit_result = run_command('git', 'rev-parse', '--short=12', 'HEAD', check: false)
git_status_result = run_command('git', 'status', '--porcelain', check: false)
benchmark_git_commit = git_commit_result.returncode() == 0 ? git_commit_result.stdout().strip() : 'unavailable'
benchmark_git_dirty = 'unavailable'
if git_status_result.returncode() == 0
  benchmark_git_dirty = git_status_result.stdout().strip() == '' ? 'false' : 'true'
endif
benchmark_compiler_flags = 'buildtype=' + get_option('buildtype')
benchmark_compiler_flags += ';optimization=' + get_option('optimization')
benchmark_compiler_flags += ';cpp_args=' + ' '.join(get_option('cpp_args'))
benchmark_compiler_flags += ';sanitize=' + get_option('b_sanitize')
benchmark_compiler_flags += ';coverage=' + (get_option('b_coverage') ? 'true' : 'false')
benchmark_compiler_flags += ';profiling=' + (get_option('profiling') ? 'true' : 'false')
benchmark_compiler_flags += ';default_library=' + get_option('default_library')
benchmark_compiler_flags += ';cpp_link_args=' + ' '.join(get_option('cpp_link_args'))

benchmark_build_config = configuration_data()
benchmark_build_config.set('PERNIX_BENCH_PROJECT_VERSION', meson.project_version())
benchmark_build_config.set('PERNIX_BENCH_GIT_COMMIT', benchmark_git_commit)
benchmark_build_config.set('PERNIX_BENCH_GIT_DIRTY', benchmark_git_dirty)
benchmark_build_config.set('PERNIX_BENCH_BUILD_TYPE', get_option('buildtype'))
benchmark_build_config.set('PERNIX_BENCH_COMPILER_ID', cpp_compiler.get_id())
benchmark_build_config.set('PERNIX_BENCH_COMPILER_VERSION', cpp_compiler.version())
benchmark_build_config.set('PERNIX_BENCH_COMPILER_FLAGS', benchmark_compiler_flags)
benchmark_build_config.set('PERNIX_BENCH_LTO', get_option('b_lto') ? 'true' : 'false')
benchmark_build_config.set('PERNIX_BENCH_GOOGLE_BENCHMARK_VERSION', benchmark_dep.version())
benchmark_build_config.set('PERNIX_BENCH_MESON_VERSION', meson.version())
benchmark_build_config.set('PERNIX_BENCH_COMPILED_BACKENDS', ','.join(compiled_backends))
benchmark_build_config.set('PERNIX_BENCH_TARGET_ARCH', host_arch)
benchmark_build_config.set('PERNIX_BENCH_OPENMP_AVAILABLE', openmp_enabled ? 'true' : 'false')

benchmark_build_config_header = configure_file(
  input: 'benchmark_build_config.hpp.in',
  output: 'benchmark_build_config.hpp',
  configuration: benchmark_build_config,
)

benchmark_cpp_args = []
if get_option('profiling')
  benchmark_cpp_args += cpp_compiler.get_supported_arguments(['-fno-omit-frame-pointer'])
endif
# Ask GCC's collector to trade some compile time for a bounded working set while
# compiling the typed registration registry and operation-specific runners.
if cpp_compiler.get_id() == 'gcc'
  benchmark_cpp_args += cpp_compiler.get_supported_arguments([
    '--param=ggc-min-expand=20', '--param=ggc-min-heapsize=32768',
  ])
endif
# Keep benchmark registration practical to cross-compile and to build alongside
# CUDA. Timed stage kernels remain in their independently optimized libraries.
if meson.is_cross_build() or cuda_enabled
  benchmark_cpp_args += cpp_compiler.get_supported_arguments(['-O0'])
endif

benchmark_exe = executable(
  'pernix-bench',
  files(
    'main.cpp',
    'runtime_dispatch.cpp',
    'runner_dispatch.cpp',
    'compress_runner.cpp',
    'decompress_runner.cpp',
    'compress_direct_runner.cpp',
    'compress_staged_runner.cpp',
    'compress_fused_runner.cpp',
    'decompress_direct_runner.cpp',
    'decompress_staged_runner.cpp',
    'decompress_fused_runner.cpp',
    'numerical_stage_runner.cpp',
    'pack_signed_runner.cpp',
    'pack_raw_runner.cpp',
    'unpack_runner.cpp',
  ) + (cuda_enabled ? files('cuda_bench.cpp') : []),
  benchmark_build_config_header,
  # A relative include directory adds both this source directory and its
  # corresponding build directory, including the generated config header.
  include_directories: include_directories('.'),
  dependencies: [pernix_dep, validation_dep, benchmark_dep] + (cuda_enabled ? [pernix_cuda_dep] : []),
  cpp_args: benchmark_cpp_args + (cuda_enabled ? ['-DPERNIX_BENCHMARK_CUDA=1'] : []),
  install: false,
)

benchmark(
  'pernix-benchmark-smoke',
  benchmark_exe,
  args: ['--pernix-suite=smoke', '--benchmark_min_time=0.001s', '--benchmark_repetitions=1'],
  suite: ['benchmark', 'smoke'],
  timeout: 180,
)

subdir('tools/header_only')
