cuda_arch_args = []
cuda_arch_ids = []
cuda_min_arch = 999
foreach arch : get_option('pernix_cuda_architectures')
  arch_id = arch.replace('.', '')
  if arch_id.to_int() < 20
    error('Invalid CUDA architecture "' + arch + '"; use compute capability notation such as 61 or 8.9')
  endif
  if arch_id.to_int() < cuda_min_arch
    cuda_min_arch = arch_id.to_int()
  endif
  cuda_arch_ids += [arch_id]
  cuda_arch_args += ['-gencode=arch=compute_' + arch_id + ',code=[sm_' + arch_id + ',compute_' + arch_id + ']']
endforeach
if cuda_arch_ids.length() == 0
  error('pernix_cuda_architectures must contain at least one compute capability')
endif
cuda_compile_args = ['--std=c++20', '--fmad=false', '--ftz=false', '-Wno-deprecated-gpu-targets',
  '-DPERNIX_CUDA_MIN_COMPUTE_CAPABILITY=' + cuda_min_arch.to_string()] + cuda_arch_args
if get_option('pernix_cuda_line_info')
  cuda_compile_args += ['-lineinfo']
endif
cuda_link_args = ['-Wno-deprecated-gpu-targets'] + cuda_arch_args

pernix_cuda_lib = library(
  'pernix_cuda',
  files('operations.cu', 'host_pipeline.cpp'),
  include_directories: project_include,
  cuda_args: cuda_compile_args,
  link_args: cuda_link_args,
  dependencies: [cuda_runtime_dep],
  install: get_option('install'),
)

pernix_cuda_dep = declare_dependency(
  include_directories: project_include,
  link_with: pernix_cuda_lib,
  dependencies: [cuda_runtime_dep],
  compile_args: ['-DPERNIX_CUDA_COMPILED=1'],
)

if get_option('install')
  pkgconfig = import('pkgconfig')
  fs = import('fs')
  cuda_compiler_program = find_program(cuda_compiler.cmd_array()[0], native: false)
  cuda_toolkit_root = fs.parent(fs.parent(cuda_compiler_program.full_path()))
  cuda_public_cflags = ['-I' + join_paths(cuda_toolkit_root, 'include')]
  pkgconfig.generate(
    name: 'pernix-cuda',
    filebase: 'pernix-cuda',
    description: 'PERNIX optional CUDA device stages',
    version: meson.project_version(),
    libraries: [pernix_cuda_lib, cuda_runtime_dep],
    extra_cflags: cuda_public_cflags,
  )
endif
