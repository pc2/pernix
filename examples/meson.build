cpp_example = executable(
  'pernix_example_cpp',
  files('cpp/roundtrip.cpp'),
  dependencies: pernix_dep,
  install: false,
)
test('pernix-example-cpp', cpp_example, suite: 'examples')

c_example = executable(
  'pernix_example_c',
  files('c/roundtrip.c'),
  dependencies: pernix_dep,
  c_args: common_c_args,
  install: false,
)
test('pernix-example-c', c_example, suite: 'examples')

direct_example = executable(
  'pernix_example_direct_cpp',
  files('cpp/direct_typed.cpp'),
  dependencies: pernix_header_only_dep,
  install: false,
)
test('pernix-example-direct-cpp', direct_example, suite: 'examples')

if fortran_enabled
  fortran_example = executable(
    'pernix_example_fortran',
    files('fortran/roundtrip.f90'),
    dependencies: [pernix_dep, pernix_fortran_dep],
    install: false,
  )
  test('pernix-example-fortran', fortran_example, suite: 'examples')
endif
