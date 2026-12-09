# Language bindings

## Fortran

The optional Fortran bindings require a Fortran compiler. Configure, build, and run their test with:

```bash
meson setup build-fortran --buildtype=release -Dfortran=enabled -Dtests=enabled -Dexamples=true
meson compile -C build-fortran
meson test -C build-fortran --suite fortran --print-errorlogs
```

The Fortran modules in `fortran/src` bind to PERNIX's C ABI. They expose dispatcher creation/destruction and f32/f64
compression and decompression. The `fortran/meson.build` file also adds the round-trip test and example when tests and
examples are enabled.
