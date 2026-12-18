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

if 'arm64-neon-stages' in compiled_backends
  neon_stages_example = executable(
    'pernix_example_neon_stages',
    files('cpp/neon_stages.cpp'),
    dependencies: pernix_dep,
    install: false,
  )
  test('pernix-example-neon-stages', neon_stages_example, suite: 'examples')
endif

if 'arm64-sve-stages' in compiled_backends
  sve_stages_example = executable(
    'pernix_example_sve_stages',
    files('cpp/sve_stages.cpp'),
    dependencies: pernix_dep,
    install: false,
  )
  test('pernix-example-sve-stages', sve_stages_example, suite: 'examples')
endif

if 'arm64-sve2-stages' in compiled_backends
  sve2_stages_example = executable(
    'pernix_example_sve2_stages',
    files('cpp/sve2_stages.cpp'),
    dependencies: pernix_dep,
    install: false,
  )
  test('pernix-example-sve2-stages', sve2_stages_example, suite: 'examples')
endif

if 'arm64-neon-fusion' in compiled_backends or 'arm64-sve-fusion' in compiled_backends
  arm64_fusion_example = executable(
    'pernix_example_arm64_fusion',
    files('cpp/arm64_fusion.cpp'),
    dependencies: pernix_dep,
    install: false,
  )
  test('pernix-example-arm64-fusion', arm64_fusion_example, suite: 'examples')
endif

if fortran_enabled
  fortran_example = executable(
    'pernix_example_fortran',
    files('fortran/roundtrip.f90'),
    dependencies: [pernix_dep, pernix_fortran_dep],
    install: false,
  )
  test('pernix-example-fortran', fortran_example, suite: 'examples')
endif

if cuda_enabled
  cuda_foundation_example = executable(
    'pernix_example_cuda_foundation',
    files('cpp/cuda_foundation.cpp'),
    dependencies: [pernix_cuda_dep],
    install: false,
  )
  cuda_execution_example = executable(
    'pernix_example_cuda_execution',
    files('cpp/cuda_execution.cpp'),
    dependencies: [pernix_dep, pernix_cuda_dep],
    install: false,
  )
  test('pernix-example-cuda-execution', cuda_execution_example, suite: ['cuda', 'examples'], timeout: 900)
endif
