fortran_sources = files('src/compression.f90', 'src/decompression.f90', 'src/dispatcher.f90')
pernix_fortran_lib = library(
  'pernix_bindings_fortran',
  fortran_sources,
  dependencies: pernix_dep,
  install: get_option('install'),
  install_dir: get_option('libdir'),
)
pernix_fortran_dep = declare_dependency(
  link_with: pernix_fortran_lib,
  dependencies: pernix_dep,
)

if get_option('install')
  fs = import('fs')
  fortran_module_dir = meson.current_build_dir() / (fs.name(pernix_fortran_lib.full_path()) + '.p')
  meson.add_install_script(
    python3,
    files('../../packaging/install_fortran_modules.py'),
    fortran_module_dir,
    get_option('includedir') / 'pernix' / 'fortran',
  )
  pkgconfig = import('pkgconfig')
  pkgconfig.generate(
    pernix_fortran_lib,
    name: 'PERNIX Fortran bindings',
    filebase: 'pernix-fortran',
    description: 'PERNIX Fortran bindings',
    version: meson.project_version(),
    requires: 'pernix',
    subdirs: 'pernix/fortran',
  )
endif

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
