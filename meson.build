project(
  'pernix',
  ['c', 'cpp'],
  version: '0.1.0',
  meson_version: '>=1.2.0',
  default_options: [
    'c_std=c11',
    'cpp_std=c++20',
    'warning_level=2',
  ],
)

c_compiler = meson.get_compiler('c')
cpp_compiler = meson.get_compiler('cpp')
host_arch = host_machine.cpu_family()
compiled_backends = ['scalar']

fortran_option = get_option('fortran')
fortran_enabled = false
if fortran_option.enabled()
  add_languages('fortran', native: false, required: true)
  fortran_enabled = true
elif fortran_option.auto()
  fortran_enabled = add_languages('fortran', native: false, required: false)
endif

if get_option('install_docs') and get_option('docs').disabled()
  error('install_docs=true requires docs=enabled')
endif
if get_option('install_docs') and not get_option('install')
  error('install_docs=true requires install=true')
endif
if get_option('install_consumer_tests').enabled() and not get_option('install')
  error('install_consumer_tests=enabled requires install=true')
endif
if get_option('install_consumer_tests').enabled() and get_option('tests').disabled()
  error('install_consumer_tests=enabled requires tests=enabled or auto')
endif

subdir('src')

python3 = find_program('python3', required: false)
clang_format = find_program('clang-format', required: false)
if python3.found() and clang_format.found()
  run_target(
    'clang-format',
    command: [python3, files('tools/clang_format.py'), '--formatter', clang_format],
  )
  run_target(
    'clang-format-check',
    command: [python3, files('tools/clang_format.py'), '--check', '--formatter', clang_format],
  )
endif

if fortran_enabled
  subdir('bindings/fortran')
endif

if get_option('examples')
  subdir('examples')
endif

if not get_option('docs').disabled()
  if not python3.found()
    error('Python 3 is required to generate documentation')
  endif
  docs_required = get_option('docs').enabled() or get_option('install_docs')
  doxygen = find_program('doxygen', required: docs_required)
  if doxygen.found()
    docs_config_data = configuration_data()
    docs_config_data.set('PERNIX_SOURCE_DIR', meson.current_source_dir())
    docs_config_data.set('PERNIX_DOC_OUTPUT_DIR', meson.current_build_dir() / 'docs')
    docs_config_data.set('PERNIX_VERSION', meson.project_version())
    docs_config = configure_file(
      input: 'packaging/Doxyfile.in',
      output: 'Doxyfile',
      configuration: docs_config_data,
    )
    docs_target = custom_target(
      'pernix-docs',
      input: docs_config,
      output: 'pernix-docs.html',
      command: [python3, files('packaging/build_docs.py'), doxygen, '@INPUT@', '@OUTPUT@'],
      build_by_default: get_option('docs').enabled() or get_option('install_docs'),
      console: true,
    )
    if get_option('install_docs')
      meson.add_install_script(
        python3,
        files('packaging/install_docs.py'),
        meson.current_build_dir() / 'docs/html',
        get_option('datadir') / 'doc/pernix',
      )
    endif
  endif
endif

if not get_option('tests').disabled()
  subdir('tests')
endif

summary({
  'Project version': meson.project_version(),
  'Target architecture': host_arch,
  'C compiler': c_compiler.get_id() + ' ' + c_compiler.version(),
  'C++ compiler': cpp_compiler.get_id() + ' ' + cpp_compiler.version(),
  'Build type': get_option('buildtype'),
  'Library type': get_option('default_library'),
  'Compiled backends': ', '.join(compiled_backends),
  'Runtime backend support': 'checked against CPU, OS state, and codec capabilities',
  'Tests': not get_option('tests').disabled(),
  'Examples': get_option('examples'),
  'Fortran': fortran_enabled,
  'Documentation': not get_option('docs').disabled(),
  'LTO': get_option('b_lto'),
  'Sanitizers': get_option('b_sanitize'),
  'Coverage': get_option('b_coverage'),
}, section: 'PERNIX configuration', bool_yn: true)
