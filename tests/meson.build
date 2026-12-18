if get_option('tests').disabled()
  subdir_done()
endif

gtest_dep = dependency(
  'gtest',
  main: true,
  required: get_option('tests'),
  fallback: ['gtest', 'gtest_main_dep'],
)

if not gtest_dep.found()
  message('GoogleTest was not found; test targets are disabled because tests=auto')
  subdir_done()
endif

test_include = include_directories('.', 'include')
gtest_args = ['-DPERNIX_TEST_BLOCK_SIZE=' + get_option('test_block_size')]
test_driver_args = gtest_args
if meson.is_cross_build()
  test_driver_args += cpp_compiler.get_supported_arguments(['-O0'])
endif

compiled_test_sources = files(
  'deterministic_correctness_tests.cpp',
  'fallback_tests.cpp',
  'pack_tables_tests.cpp',
  'simd_tests.cpp',
  'unpack_tables_tests.cpp',
  'codec_matrix_tests.cpp',
  'direct_backend_tests.cpp',
  'scalar_patterns_tests.cpp',
  'execution_tests.cpp',
  'execution_codec_tests.cpp',
  'bmi2_stage_tests.cpp',
  'avx2_stage_tests.cpp',
  'avx512f_stage_tests.cpp',
  'arm64_neon_stage_tests.cpp',
  'arm64_sve_stage_tests.cpp',
  'arm64_sve2_stage_tests.cpp',
  'avx2_packing_tests.cpp',
  'avx512vbmi_packing_tests.cpp',
  'x86_fusion_tests.cpp',
  'runtime_pipeline_tests.cpp',
  'execution_domain_tests.cpp',
)
if host_arch in ['aarch64', 'arm64']
  compiled_test_sources += files('arm64_fusion_tests.cpp')
endif

compiled_tests = executable(
  'pernix-tests',
  compiled_test_sources + (not get_option('benchmarks').disabled() ? files('benchmark_framework_tests.cpp') : []),
  include_directories: test_include,
  dependencies: [pernix_dep, gtest_dep, validation_dep],
  cpp_args: test_driver_args,
  install: false,
)
compiled_test_timeout = host_arch in ['aarch64', 'arm64'] ? 900 : 180
test('pernix-compiled-tests', compiled_tests, protocol: 'gtest', suite: ['unit', 'codec', 'backend', 'matrix', 'cpp-api'],
  timeout: compiled_test_timeout)

if cuda_enabled
  cuda_tests = executable(
    'pernix-cuda-tests',
    files('cuda_tests.cpp', 'cuda_execution_tests.cpp'),
    include_directories: test_include,
    dependencies: [pernix_dep, pernix_cuda_dep, gtest_dep, validation_dep],
    install: false,
  )
  test('pernix-cuda-tests', cuda_tests, protocol: 'gtest', suite: ['cuda', 'device'], timeout: 900)
endif

if 'arm64-sve2-stages' in compiled_backends
  sve2_probe = executable(
    'pernix-sve2-probe',
    files('../validation/arm64_sve2_probe.cpp'),
    include_directories: include_directories('../include'),
    cpp_args: ['-march=armv8-a+sve2', '-msve-vector-bits=scalable', '-fno-lto'],
    install: false,
  )
endif

header_only_tests = executable(
  'pernix-header-only-tests',
  files('header_only_tests.cpp', 'codec_matrix_tests.cpp'),
  include_directories: test_include,
  dependencies: [pernix_header_only_dep, gtest_dep],
  cpp_args: test_driver_args,
  install: false,
)
test('pernix-header-only-tests', header_only_tests, protocol: 'gtest', suite: ['unit', 'header-only'],
  env: ['PERNIX_TEST_REQUIRED_BACKENDS='], timeout: 180)

header_execution_tests = executable(
  'pernix-header-execution-tests', files('execution_tests.cpp'),
  dependencies: [pernix_header_only_dep, gtest_dep], install: false,
)
test('pernix-header-execution-tests', header_execution_tests, protocol: 'gtest', suite: ['unit', 'header-only'])

if openmp_enabled
  header_openmp_tests = executable(
    'pernix-header-openmp-tests', files('execution_tests.cpp'),
    dependencies: [pernix_header_only_openmp_dep, gtest_dep], install: false,
  )
  test('pernix-header-openmp-tests', header_openmp_tests, protocol: 'gtest', suite: ['unit', 'header-only', 'openmp'])

  mixed_sequential = static_library(
    'pernix-mixed-sequential', files('mixed_execution_sequential.cpp'), dependencies: pernix_header_only_dep, install: false,
  )
  mixed_openmp = static_library(
    'pernix-mixed-openmp', files('mixed_execution_openmp.cpp'), dependencies: pernix_header_only_openmp_dep, install: false,
  )
  mixed_execution = executable(
    'pernix-mixed-execution', files('mixed_execution_main.cpp'), link_with: [mixed_sequential, mixed_openmp],
    dependencies: openmp_dependencies, install: false,
  )
  test('pernix-mixed-execution', mixed_execution, suite: ['unit', 'header-only', 'openmp'])
endif

foreach c_api_test : [
  ['pernix-c-api-roundtrip', 'c_api_roundtrip.c'],
  ['pernix-c-api-validation', 'c_api_validation.c'],
  ['pernix-c-api-matrix', 'c_api_matrix.c'],
  ['pernix-execution-c-api', 'execution_c_api.c'],
]
  test_exe = executable(
    c_api_test[0],
    files(c_api_test[1]),
    dependencies: pernix_dep,
    c_args: common_c_args,
    install: false,
  )
  test(c_api_test[0], test_exe, suite: ['c-api', 'contract'])
endforeach
