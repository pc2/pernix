validation_compile_args = []
if openmp_enabled
  validation_compile_args += ['-DPERNIX_BENCHMARK_OPENMP=1']
endif

validation_dep = declare_dependency(
  include_directories: include_directories('..'),
  compile_args: validation_compile_args,
  dependencies: openmp_dependencies,
)
