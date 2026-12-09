scalar_backend = static_library(
  '_pernix_scalar',
  files('fallback_compression.cpp', 'fallback_decompression.cpp'),
  include_directories: project_include,
  cpp_args: common_cpp_args + ['-DPERNIX_BUILD_LIB=1'],
  pic: true,
  install: false,
)
backend_targets += [scalar_backend]
