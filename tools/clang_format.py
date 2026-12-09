#!/usr/bin/env python3
"""Format or check source files using the repository's clang-format config."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("include", "src", "tests", "examples", "bindings")
SUFFIXES = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if formatting changes are needed")
    parser.add_argument("--formatter", default="clang-format", help="clang-format executable")
    args = parser.parse_args()

    source_files = sorted(
        path
        for directory in SOURCE_DIRS
        for path in (ROOT / directory).rglob("*")
        if path.is_file() and path.suffix in SUFFIXES
    )
    if not source_files:
        return 0

    command = [args.formatter]
    command += ["--dry-run", "--Werror"] if args.check else ["-i"]
    command.extend(str(path) for path in source_files)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
