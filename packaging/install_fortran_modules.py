#!/usr/bin/env python3
"""Install the Fortran module files emitted for the binding library."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: install_fortran_modules.py SOURCE_DIR RELATIVE_DESTINATION")
    source = Path(sys.argv[1])
    modules = [*source.glob("*.mod"), *source.glob("*.smod")]
    if not modules:
        raise SystemExit(f"Fortran module files were not generated in {source}")
    destination = Path(os.environ["MESON_INSTALL_DESTDIR_PREFIX"]) / sys.argv[2]
    destination.mkdir(parents=True, exist_ok=True)
    for module in modules:
        shutil.copy2(module, destination / module.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
