#!/usr/bin/env python3
"""Install the generated Doxygen site under the configured install prefix."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: install_docs.py SOURCE_DIR RELATIVE_DESTINATION")
    source = Path(sys.argv[1])
    prefix = Path(os.environ["MESON_INSTALL_DESTDIR_PREFIX"])
    destination = prefix / sys.argv[2]
    if not (source / "index.html").is_file():
        raise SystemExit(f"Doxygen output is missing: {source / 'index.html'}")
    shutil.copytree(source, destination, dirs_exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
