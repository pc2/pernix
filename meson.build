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

cuda_enabled = false
cuda_option = get_option('cuda')
if not cuda_option.disabled()
  cuda_enabled = add_languages('cuda', native: false, required: cuda_option)
endif
if cuda_enabled
  cuda_compiler = meson.get_compiler('cuda')
  cuda_runtime_dep = dependency('cuda', modules: ['cudart'], static: false, required: true)
endif

fortran_option = get_option('fortran')
fortran_enabled = false
if fortran_option.enabled()
  add_languages('fortran', native: false, required: true)
  fortran_enabled = true
elif fortran_option.auto()
  fortran_enabled = add_languages('fortran', native: false, required: false)
endif

openmp_enabled = false
openmp_dependencies = []
if not get_option('openmp').disabled()
  openmp_dep = dependency('openmp', language: 'cpp', required: get_option('openmp'))
  if openmp_dep.found()
    openmp_enabled = true
    openmp_dependencies += [openmp_dep]
  endif
endif

subdir('src')

subdir('validation')

if fortran_enabled
  subdir('bindings/fortran')
endif

if get_option('examples')
  subdir('examples')
endif

if not get_option('tests').disabled()
  subdir('tests')
endif

if not get_option('benchmarks').disabled()
  subdir('benchmarks')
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
  'Benchmarks': not get_option('benchmarks').disabled(),
  'OpenMP production execution': openmp_enabled,
  'Examples': get_option('examples'),
  'Fortran': fortran_enabled,
  'CUDA device stages': cuda_enabled,
  'CUDA architectures': cuda_enabled ? ', '.join(get_option('pernix_cuda_architectures')) : 'disabled',
  'CUDA device line info': cuda_enabled ? get_option('pernix_cuda_line_info') : false,
  'LTO': get_option('b_lto'),
  'Sanitizers': get_option('b_sanitize'),
  'Coverage': get_option('b_coverage'),
}, section: 'PERNIX configuration', bool_yn: true)
