fortran_sources = files('src/compression.f90', 'src/decompression.f90', 'src/dispatcher.f90')
pernix_fortran_lib = library(
  'pernix_bindings_fortran',
  fortran_sources,
  dependencies: pernix_dep,
  install: false,
)
pernix_fortran_dep = declare_dependency(
  link_with: pernix_fortran_lib,
  dependencies: pernix_dep,
)

if not get_option('tests').disabled()
  fortran_test_dependencies = [pernix_fortran_dep]
  openmp_fortran = dependency('openmp', language: 'fortran', required: false)
  if openmp_fortran.found()
    fortran_test_dependencies += [openmp_fortran]
  endif
  fortran_test = executable(
    'pernix_fortran_tests',
    files('main.f90'),
    dependencies: fortran_test_dependencies,
    install: false,
  )
  test('pernix-fortran-roundtrip', fortran_test, suite: ['integration', 'fortran'])
endif
