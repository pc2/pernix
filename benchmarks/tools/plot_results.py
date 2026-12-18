#!/usr/bin/env python3
"""Write a dependency-free publication-ready SVG from analysis-v1 JSON."""

from __future__ import annotations

import argparse
import html
import json
import pathlib
import sys


def render(summary: dict, output: pathlib.Path, contains: str = "") -> None:
    rows = [row for row in summary.get("summaries", []) if contains in row.get("name", "")]
    if not rows:
        raise ValueError("no analysis rows match the requested filter")
    width, height = 1200, max(500, 140 + 38 * len(rows))
    left, right, top, bottom = 430, 50, 60, 55
    max_value = max(float(row["median_seconds"]) for row in rows)
    max_value = max_value or 1.0
    plot_width = width - left - right
    row_height = (height - top - bottom) / len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:22px;font-weight:bold}.label{font-size:12px}.axis{stroke:#444;stroke-width:1}.bar{fill:#276FBF}.error{stroke:#182F4D;stroke-width:2}</style>',
             f'<text class="title" x="{left}" y="30">PERNIX benchmark median execution time</text>',
             f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>']
    for index, row in enumerate(rows):
        y = top + row_height * (index + 0.5)
        median = float(row["median_seconds"])
        x_end = left + plot_width * median / max_value
        parts.append(f'<text class="label" x="{left-12}" y="{y+4:.2f}" text-anchor="end">{html.escape(row["experiment_id"] + " | " + row["name"])}</text>')
        parts.append(f'<rect class="bar" x="{left}" y="{y-8:.2f}" width="{max(1,x_end-left):.2f}" height="16"/>')
        lo, hi = row.get("median_ci95_low_seconds"), row.get("median_ci95_high_seconds")
        if lo is not None and hi is not None:
            x1 = left + plot_width * float(lo) / max_value
            x2 = left + plot_width * float(hi) / max_value
            parts.append(f'<line class="error" x1="{x1:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y:.2f}"/>')
            parts.append(f'<line class="error" x1="{x1:.2f}" y1="{y-5:.2f}" x2="{x1:.2f}" y2="{y+5:.2f}"/>')
            parts.append(f'<line class="error" x1="{x2:.2f}" y1="{y-5:.2f}" x2="{x2:.2f}" y2="{y+5:.2f}"/>')
        parts.append(f'<text class="label" x="{min(x_end+7,width-right-30):.2f}" y="{y+4:.2f}">{median:.4g} s</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>')
    parts.append(f'<text class="label" x="{left}" y="{height-18}">Median wall/device execution time in seconds; bars show all observations; whiskers show bootstrap median 95% CI when n ≥ 5.</text>')
    parts.append('</svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--contains", default="")
    args = parser.parse_args(argv)
    try:
        render(json.loads(args.analysis.read_text(encoding="utf-8")), args.output, args.contains)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"plot failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
