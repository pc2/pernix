#!/usr/bin/env python3
"""Install PERNIX into a temporary prefix and exercise installed consumers."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: run-consumer-tests.py BUILD_DIR SOURCE_DIR")
    build_dir = Path(sys.argv[1]).resolve()
    source_dir = Path(sys.argv[2]).resolve()
    meson = shutil.which("meson")
    cmake = shutil.which("cmake")
    pkg_config = shutil.which("pkg-config")
    if not meson or not cmake or not pkg_config:
        raise SystemExit("meson, cmake, and pkg-config are required for installed-consumer tests")

    with tempfile.TemporaryDirectory(prefix="pernix-install-consumer-") as temp_name:
        temp = Path(temp_name)
        destdir = temp / "stage"
        prefix = destdir / "usr" / "local"
        consumer_build = temp / "cmake-consumer"

        run([meson, "install", "-C", str(build_dir), "--no-rebuild", "--destdir", str(destdir)])
        if not (prefix / "include/pernix/pernix.hpp").is_file():
            raise SystemExit("installed public headers are missing or have the wrong directory layout")

        env = os.environ.copy()
        env["PKG_CONFIG_PATH"] = ""
        pkgconfig_dirs = sorted(prefix.rglob("pkgconfig"))
        env["PKG_CONFIG_LIBDIR"] = os.pathsep.join(str(p) for p in pkgconfig_dirs)
        env["PKG_CONFIG_SYSROOT_DIR"] = str(destdir)
        library_dirs = sorted({p.parent for p in prefix.rglob("libpernix.so*")})
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(p) for p in library_dirs] + [env.get("LD_LIBRARY_PATH", "")])

        run([
            cmake,
            "-S", str(source_dir / "install_consumer"),
            "-B", str(consumer_build),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_BUILD_TYPE=Release",
        ], env=env)
        run([cmake, "--build", str(consumer_build), "--parallel", "2"], env=env)
        run(["ctest", "--test-dir", str(consumer_build), "--output-on-failure"], env=env)

        c_flags = shlex.split(subprocess.check_output([pkg_config, "--static", "--cflags", "--libs", "pernix"], env=env, text=True))
        c_source = source_dir / "install_consumer" / "main.c"
        c_executable = temp / "pkg-config-c-consumer"
        run([shutil.which("cc") or "cc", str(c_source), *c_flags, "-o", str(c_executable)], env=env)
        run([str(c_executable)], env=env)

        cpp_flags = shlex.split(subprocess.check_output([pkg_config, "--cflags", "pernix-header-only"], env=env, text=True))
        cpp_source = source_dir / "install_consumer" / "main_header_only.cpp"
        cpp_executable = temp / "pkg-config-header-only-consumer"
        run([shutil.which("c++") or "c++", "-std=c++20", str(cpp_source), *cpp_flags, "-o", str(cpp_executable)], env=env)
        run([str(cpp_executable)], env=env)

        if subprocess.run([pkg_config, "--exists", "pernix-fortran"], env=env, check=False).returncode == 0:
            fortran_compiler = shutil.which("gfortran")
            if not fortran_compiler:
                raise SystemExit("gfortran is required to validate the installed Fortran package")
            fortran_flags = shlex.split(
                subprocess.check_output([pkg_config, "--static", "--cflags", "--libs", "pernix-fortran"], env=env, text=True)
            )
            fortran_source = source_dir.parent / "bindings" / "fortran" / "main.f90"
            fortran_executable = temp / "pkg-config-fortran-consumer"
            run([fortran_compiler, str(fortran_source), *fortran_flags, "-o", str(fortran_executable)], env=env)
            run([str(fortran_executable)], env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
