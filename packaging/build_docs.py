#!/usr/bin/env python3
"""Run Doxygen and expose its generated index as a Meson target output."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit("usage: build_docs.py DOXYGEN CONFIG OUTPUT")
    doxygen, config_name, output_name = sys.argv[1:]
    subprocess.run([doxygen, config_name], check=True)
    config = Path(config_name).read_text()
    output_directory = next(line.split("=", 1)[1].strip() for line in config.splitlines() if line.startswith("OUTPUT_DIRECTORY"))
    html_directory = next(line.split("=", 1)[1].strip() for line in config.splitlines() if line.startswith("HTML_OUTPUT"))
    shutil.copyfile(Path(output_directory) / html_directory / "index.html", output_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
