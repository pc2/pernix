#!/usr/bin/env python3
"""Reproducibly inventory Git-tracked PERNIX files and conservative file clones.

Run from any directory inside the checkout:
    python3 tools/cleanup/audit_inventory.py [--output docs/cleanup/02-file-index.md]

The clone checks are deliberately conservative: byte-identical groups are exact;
C/C++ tokens are compared after comments and whitespace are discarded. Semantic
clone decisions still require source review and are documented separately.
"""

from __future__ import annotations

import argparse
import hashlib
import posixpath
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

try:
    import pygments
    from pygments import lex
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Comment, Whitespace
except ImportError:  # SLOC is supplementary; inventory remains usable without Pygments.
    pygments = None

ROOT = Path(__file__).resolve().parents[2]
LANGUAGE = {
    ".c": "C",
    ".h": "C/C++ header",
    ".cc": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".hpp": "C++ header",
    ".hh": "C++ header",
    ".cu": "CUDA C++",
    ".cuh": "CUDA C++ header",
    ".f90": "Fortran",
    ".py": "Python",
    ".sh": "Shell",
    ".json": "JSON",
    ".yml": "YAML",
    ".yaml": "YAML",
    ".md": "Markdown",
    ".txt": "Text",
    ".ini": "INI",
    ".wrap": "Meson wrap",
    ".build": "Meson",
    ".options": "Meson options",
    ".toml": "TOML",
    ".in": "Template",
}
CODE_SUFFIXES = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".cu", ".cuh"}
TOKEN_RE = re.compile(
    r'''(?:u8|u|U|L)?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|'''
    r'''(?:[A-Za-z_][A-Za-z_0-9]*|(?:\d+(?:\.\d*)?)(?:[eEpP][+-]?\d+)?[A-Za-z_0-9]*|'''
    r'''::|->|\+\+|--|<<=?|>>=?|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|\.\.\.|[^\s])'''
)
TYPE_RE = re.compile(r"\b(class|struct|enum(?:\s+class)?|union|concept)\s+([A-Za-z_]\w*)")
ALIAS_RE = re.compile(r"\b(?:using|typedef)\s+([A-Za-z_]\w*)")
CONST_RE = re.compile(r"\b(?:inline\s+)?(?:static\s+)?(?:constexpr|constinit)\s+[\w:<>,*&\s]+\s+([A-Za-z_]\w*)\s*(?==|;|\[|\{)")
FUNC_RE = re.compile(
    r"(?m)^\s*(?:\[\[.*?\]\]\s*)?(?:[\w:<>,*&~]+\s+)+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept(?:\([^)]*\))?\s*)?(?:\{|;)$"
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
MESON_STRING_RE = re.compile(r"['\"]([^'\"\n]+)['\"]")
TEMPLATE_RE = re.compile(r"\btemplate\s*<")
REVIEW_LINKS = {
    "src/cpu/scalar/features.cpp": ["DUP-F-001"],
    "src/cpu/x86_64/features.cpp": ["DUP-F-001"],
    "src/cpu/arm64/features.cpp": ["DUP-F-001"],
    "include/pernix/dispatch/select_impl.h": ["DUP-C-001", "LUT-009"],
    "src/cpu/arm64/neon/decompression.cpp": ["DUP-C-002"],
    "src/cpu/arm64/sve2/decompression.cpp": ["DUP-C-002"],
    "src/cpu/arm64/sve/packing.cpp": ["DUP-C-003"],
    "src/cpu/arm64/sve2/packing.cpp": ["DUP-C-003"],
    "src/cuda/operations.cu": ["CT-003", "LUT-006", "LUT-007"],
    "benchmarks/operations/compress.hpp": ["DUP-C-004"],
    "benchmarks/operations/decompress.hpp": ["DUP-C-004"],
}
SLOC_LEXERS = {
    ".c": ("c", "C"),
    ".h": ("cpp", "C++"),
    ".cc": ("cpp", "C++"),
    ".cpp": ("cpp", "C++"),
    ".cxx": ("cpp", "C++"),
    ".hpp": ("cpp", "C++"),
    ".hh": ("cpp", "C++"),
    ".cu": ("cpp", "CUDA C++"),
    ".cuh": ("cpp", "CUDA C++"),
    ".f90": ("fortran", "Fortran"),
    ".py": ("python", "Python"),
    ".sh": ("bash", "Shell"),
}


def code_line_count(text: str, suffix: str) -> tuple[str | None, int | None]:
    if pygments is None or suffix not in SLOC_LEXERS:
        return None, None
    lexer_name, language_name = SLOC_LEXERS[suffix]
    code_lines: set[int] = set()
    line_offset = 0
    for token, value in lex(text, get_lexer_by_name(lexer_name)):
        preprocessor = token in Comment.Preproc
        if token in Whitespace or (token in Comment and not preprocessor):
            line_offset += value.count("\n")
            continue
        for index, line in enumerate(value.split("\n")):
            if line.strip():
                code_lines.add(line_offset + index)
        line_offset += value.count("\n")
    return language_name, len(code_lines)


def tracked_paths(revision: str) -> list[str]:
    data = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", revision], cwd=ROOT)
    return sorted(item.decode() for item in data.split(b"\0") if item)


def strip_cpp_comments(text: str) -> str:
    """Remove C/C++ comments while preserving quoted text and token boundaries."""
    out: list[str] = []
    i = 0
    state = "normal"
    quote = ""
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "line":
            if ch == "\n":
                out.append("\n")
                state = "normal"
            i += 1
            continue
        if state == "block":
            if ch == "*" and nxt == "/":
                out.append(" ")
                i += 2
                state = "normal"
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if state == "quote":
            out.append(ch)
            if ch == "\\" and i + 1 < len(text):
                out.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                state = "normal"
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            state = "quote"
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            out.append(" ")
            i += 2
            state = "line"
        elif ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            state = "block"
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def component(path: str) -> str:
    parts = Path(path).parts
    if path.startswith("include/pernix/"):
        return "public/internal headers"
    if parts[0] == "src":
        return "production implementation"
    if parts[0] == "tests":
        return "tests"
    if parts[0] == "validation":
        return "validation"
    if parts[0] == "benchmarks":
        return "benchmarks"
    return {
        ".github": "CI",
        "bindings": "language bindings",
        "examples": "examples",
        "scripts": "scripts and automation",
        "tools": "developer tools",
        "cross": "cross-compilation",
        "containers": "development containers",
        "subprojects": "external dependency declarations",
    }.get(parts[0], "repository metadata and documentation")


def backend(path: str) -> str:
    p = path.lower()
    for key, label in (
        ("avx512vbmi", "x86-64 AVX-512VBMI"),
        ("avx512f", "x86-64 AVX-512F"),
        ("avx2", "x86-64 AVX2"),
        ("bmi2", "x86-64 BMI2"),
        ("neon", "ARM64 NEON"),
        ("sve2", "ARM64 SVE2"),
        ("sve", "ARM64 SVE"),
        ("cuda", "CUDA"),
        ("scalar", "portable scalar"),
    ):
        if key in p:
            return label
    if path.startswith("src/cpu/") or path.startswith("include/pernix/"):
        return "shared or runtime API"
    return "not backend-specific"


def role(path: str) -> str:
    name = Path(path).name.lower()
    if path.startswith("include/pernix/"):
        if "/detail/" in path or "/dispatch/" in path or "/fallback/" in path:
            return "installed internal/detail header; verify direct-consumer compatibility before changing"
        return "installed public or backend-facing header"
    if path.startswith("src/"):
        return "production implementation source; inclusion is architecture/option conditional"
    if path.startswith("tests/"):
        return "test-only source or test support"
    if path.startswith("benchmarks/"):
        return "benchmark-only source, configuration, schema, or tooling"
    if path.startswith("validation/"):
        return "validation target support"
    if name.endswith(".wrap"):
        return "dependency declaration; external dependency source is not tracked here"
    return "build, CI, example, binding, tool, or documentation support"


def local_includes(path: str, text: str, tracked: set[str]) -> list[str]:
    found: set[str] = set()
    base = Path(path).parent
    for inc in INCLUDE_RE.findall(text):
        candidates = [str((base / inc).as_posix()), inc]
        if inc.startswith("pernix/"):
            candidates.append("include/" + inc)
        for candidate in candidates:
            candidate = str(Path(candidate).as_posix())
            if candidate in tracked:
                found.add(candidate)
    return sorted(found)


def same_name_backend_peers(path: str, tracked: set[str]) -> list[str]:
    """List same-name files in another backend subtree as review leads only."""
    if not path.startswith(("src/cpu/", "include/pernix/")):
        return []
    root = "src/cpu/" if path.startswith("src/cpu/") else "include/pernix/"
    parent = Path(path).parent
    name = Path(path).name
    return sorted(
        candidate
        for candidate in tracked
        if candidate != path
        and candidate.startswith(root)
        and Path(candidate).name == name
        and Path(candidate).parent != parent
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="write Markdown index here; default is stdout")
    parser.add_argument("--baseline", default="HEAD", help="Git revision to inventory (default: HEAD)")
    args = parser.parse_args()

    baseline = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.baseline}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    paths = tracked_paths(baseline)
    for path in paths:
        expected = subprocess.check_output(["git", "rev-parse", f"{baseline}:{path}"], cwd=ROOT, text=True).strip()
        actual = subprocess.check_output(["git", "hash-object", path], cwd=ROOT, text=True).strip()
        if actual != expected:
            raise SystemExit(f"{path} differs from {baseline}; run from a worktree matching the requested baseline")
    tracked = set(paths)
    contents: dict[str, str] = {}
    exact: dict[str, list[str]] = defaultdict(list)
    normalized: dict[str, list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = {}
    file_slocs: dict[str, tuple[str | None, int | None]] = {}
    line_counts: Counter[str] = Counter()
    nonblank: Counter[str] = Counter()
    sloc: Counter[str] = Counter()
    component_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    symbol_candidates = 0
    type_candidates = 0
    function_candidates = 0
    template_candidates = 0
    constant_candidates = 0
    total_bytes = 0

    for path in paths:
        full = ROOT / path
        raw = full.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        contents[path] = text
        ext = full.suffix.lower()
        lang = LANGUAGE.get(ext, "Other")
        lines = text.splitlines()
        line_counts[lang] += len(lines)
        nonblank[lang] += sum(bool(line.strip()) for line in lines)
        sloc_language, code_lines = code_line_count(text, ext)
        file_slocs[path] = (sloc_language, code_lines)
        if sloc_language is not None and code_lines is not None:
            sloc[sloc_language] += code_lines
        language_counts[lang] += 1
        component_counts[component(path)] += 1
        total_bytes += len(raw)
        exact[hashlib.sha256(raw).hexdigest()].append(path)
        if ext in CODE_SUFFIXES:
            cleaned = strip_cpp_comments(text)
            tokens = " ".join(TOKEN_RE.findall(cleaned))
            normalized[hashlib.sha256(tokens.encode()).hexdigest()].append(path)
            types = len(TYPE_RE.findall(cleaned))
            type_candidates += types
            symbol_candidates += types + len(ALIAS_RE.findall(cleaned))
            function_candidates += len(FUNC_RE.findall(cleaned))
            template_candidates += len(TEMPLATE_RE.findall(cleaned))
            constant_candidates += len(CONST_RE.findall(cleaned))
        outgoing[path] = local_includes(path, text, tracked)

    incoming: dict[str, list[str]] = defaultdict(list)
    for source, deps in outgoing.items():
        for dep in deps:
            incoming[dep].append(source)

    meson_files = {path: contents[path] for path in paths if path.endswith("meson.build")}
    meson_refs: dict[str, list[str]] = {path: [] for path in paths}
    for build_path, source in meson_files.items():
        build_dir = Path(build_path).parent
        for literal in MESON_STRING_RE.findall(source):
            candidates = {
                posixpath.normpath((build_dir / literal).as_posix()),
                posixpath.normpath(literal),
            }
            for candidate in candidates:
                if candidate in tracked:
                    meson_refs[candidate].append(build_path)
    if "src/meson.build" in contents:
        install_text = contents["src/meson.build"]
        if "install_subdir('../include/pernix'" in install_text:
            for path in paths:
                if path.startswith("include/pernix/"):
                    meson_refs[path].append("src/meson.build (installed as include/pernix)")

    exact_groups = [group for group in exact.values() if len(group) > 1]
    normalized_groups = [group for group in normalized.values() if len(group) > 1]

    def fmt_groups(groups: list[list[str]]) -> str:
        if not groups:
            return "- none detected"
        return "\n".join("- " + ", ".join(f"`{p}`" for p in group) for group in groups)

    lines: list[str] = [
        "# File and symbol index",
        "",
        f"Audit baseline: `{baseline}`. This index is generated from that Git tree by `tools/cleanup/audit_inventory.py --baseline {baseline}`. It includes all tracked first-party files, including dependency wrap declarations. Third-party source and generated build output are absent from this tree and are excluded. The untracked `.serena/` cache is not part of the baseline.",
        "",
        "The inventory and path-level classification are mechanically measured. The `Symbols` column is a source-text candidate list, not a compiler AST guarantee; use the build graph and semantic review for instantiation and use. `Incoming` and `Outgoing` count direct tracked project includes only.",
        "",
        "## Inventory totals",
        "",
        f"- Git-tracked files: **{len(paths)}**",
        f"- Tracked bytes: **{total_bytes:,}**",
        f"- Source declaration candidates (textual estimate): **{type_candidates:,} types**, **{symbol_candidates - type_candidates:,} aliases**, **{template_candidates:,} template declarations**, **{constant_candidates:,} constexpr/constinit variables**, **{function_candidates:,} function declarations/definitions**; overloaded and macro-generated cases may be missed or double-counted.",
        "",
        "| Component | Files |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in sorted(component_counts.items()))
    lines += ["", "| Tracked-file language | Files | Physical lines | Nonblank lines |", "|---|---:|---:|---:|"]
    lines.extend(
        f"| {lang} | {language_counts[lang]} | {line_counts[lang]} | {nonblank[lang]} |"
        for lang in sorted(language_counts)
    )
    lines += [
        "",
        "Physical and nonblank line counts are exact for decoded tracked files. Nonblank lines include comments and documentation; they are not claimed as comment-free SLOC.",
        "",
        "### Lexer SLOC estimate",
        "",
        "| Source language | Files | SLOC estimate |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {lang} | {sum(1 for path in paths if file_slocs[path][0] == lang)} | {count} |"
        for lang, count in sorted(sloc.items())
    )
    lines += [
        "",
        f"SLOC counts lines containing code tokens outside comments with Pygments {pygments.__version__ if pygments else 'unavailable'}; preprocessor directives count as code. It is an estimate, not AST-level statement or symbol counting.",
        "",
        "## File-level index",
        "",
        "| Path | Language | Responsibility / backend | Lines | SLOC est. | Role / build use | Meson references | Symbols (textual candidates) | Same-name backend peers (review leads) | Duplication findings | Outgoing tracked includes | Incoming tracked includes |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|",
    ]

    for path in paths:
        full = ROOT / path
        text = contents[path]
        ext = full.suffix.lower()
        lang = LANGUAGE.get(ext, "Other")
        cleaned = strip_cpp_comments(text) if ext in CODE_SUFFIXES else ""
        symbols = [name for _, name in TYPE_RE.findall(cleaned)] + ALIAS_RE.findall(cleaned)
        symbols += CONST_RE.findall(cleaned)
        symbols += FUNC_RE.findall(cleaned)
        symbols = list(dict.fromkeys(symbols))
        omitted_symbols = max(0, len(symbols) - 12)
        symbols = symbols[:12]
        symbol_text = ", ".join(f"`{s}`" for s in symbols) if symbols else "—"
        if omitted_symbols:
            symbol_text += f", … (+{omitted_symbols} not shown)"
        _, file_sloc = file_slocs[path]
        sloc_text = str(file_sloc) if file_sloc is not None else "—"
        meson_text = ", ".join(f"`{m}`" for m in meson_refs[path]) if meson_refs[path] else "—"
        peer_paths = same_name_backend_peers(path, tracked)
        peer_text = ", ".join(f"`{p}`" for p in peer_paths) if peer_paths else "—"
        review_text = ", ".join(REVIEW_LINKS[path]) if path in REVIEW_LINKS else "—"
        outgoing_text = ", ".join(f"`{p}`" for p in outgoing[path]) if outgoing[path] else "—"
        incoming_text = ", ".join(f"`{p}`" for p in sorted(incoming.get(path, []))) if incoming.get(path) else "—"
        lines.append(
            f"| `{path}` | {lang} | {component(path)}; {backend(path)} | {len(text.splitlines())} | {sloc_text} | {role(path)} | {meson_text} | {symbol_text} | {peer_text} | {review_text} | {outgoing_text} | {incoming_text} |"
        )

    lines += [
        "",
        "## Mechanically detected file duplicates",
        "",
        "### Byte-identical",
        "",
        fmt_groups(exact_groups),
        "",
        "### C/C++ identical after comments and whitespace normalization",
        "",
        fmt_groups(normalized_groups),
        "",
        "The normalization is lexical and conservative, and covers only C/C++ source/header suffixes. It does not label structurally or semantically similar implementations as duplicates. Those families are reviewed in `03-duplication-index.md`.",
        "",
        "## Dependency index notes",
        "",
        "Direct include edges and exact Meson string-path references are provided as dependency/use evidence; headers installed through the include directory are marked accordingly. Same-name backend peers are review leads only, not claims of semantic equivalence. Hand-reviewed structural clones and their exact differences are linked through finding IDs. Conditional inclusion and direct consumer use still require build and compatibility review.",
        "",
    ]

    output = "\n".join(lines)
    if args.output:
        destination = args.output if args.output.is_absolute() else ROOT / args.output
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
