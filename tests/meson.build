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

compiled_tests = executable(
  'pernix-tests',
  files(
    'deterministic_correctness_tests.cpp',
    'fallback_tests.cpp',
    'pack_tables_tests.cpp',
    'simd_tests.cpp',
    'unpack_tables_tests.cpp',
    'codec_matrix_tests.cpp',
    'direct_backend_tests.cpp',
  ),
  include_directories: test_include,
  dependencies: [pernix_dep, gtest_dep],
  cpp_args: gtest_args,
  install: false,
)
test('pernix-compiled-tests', compiled_tests, protocol: 'gtest', suite: ['unit', 'codec', 'backend', 'matrix', 'cpp-api'], timeout: 180)

header_only_tests = executable(
  'pernix-header-only-tests',
  files('header_only_tests.cpp', 'codec_matrix_tests.cpp'),
  include_directories: test_include,
  dependencies: [pernix_header_only_dep, gtest_dep],
  cpp_args: gtest_args,
  install: false,
)
test('pernix-header-only-tests', header_only_tests, protocol: 'gtest', suite: ['unit', 'header-only'],
  env: ['PERNIX_TEST_REQUIRED_BACKENDS='], timeout: 180)

foreach c_api_test : [
  ['pernix-c-api-roundtrip', 'c_api_roundtrip.c'],
  ['pernix-c-api-validation', 'c_api_validation.c'],
  ['pernix-c-api-matrix', 'c_api_matrix.c'],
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

if get_option('install_consumer_tests').enabled()
  python = import('python').find_installation('python3')
  install_consumer_script = files('install/run-consumer-tests.py')
  test(
    'pernix-installed-consumers',
    python,
    args: [install_consumer_script, meson.project_build_root(), meson.current_source_dir()],
    suite: ['integration', 'install'],
    timeout: 240,
  )
endif
