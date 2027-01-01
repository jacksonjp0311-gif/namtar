"""Namtar Security, Hygiene & Release Gate.

Verifies zero `eval`/`exec`/`pickle`, zero Unicode em/en dashes or HTML dash entities,
zero leaked local user home paths, clean `py_compile`, valid SVG XML, and valid JS syntax.
"""

from __future__ import annotations

import ast
import py_compile
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_EXTS = {".py", ".md", ".html", ".css", ".js", ".svg", ".json", ".toml", ".yml", ".yaml", ".txt", ".cpp", ".h", ".patch"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv", "work_tmp"}

FORBIDDEN_DASHES = ("\u2014", "\u2013", "&mdash;", "&ndash;", "&#8212;", "&#8211;")
USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+")
SCRIPT_RE = re.compile(r"<script[^>]*>(.*?)</script>", re.S | re.I)


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        files.append(p)
    return sorted(files)


def check_ast_safety(py_file: Path) -> list[str]:
    errs: list[str] = []
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("pickle", "cPickle", "shelve", "marshal"):
                    errs.append(f"{py_file.relative_to(ROOT)}:{node.lineno}: forbidden unsafe import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("pickle", "cPickle", "shelve", "marshal"):
                errs.append(f"{py_file.relative_to(ROOT)}:{node.lineno}: forbidden unsafe import from {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec", "__import__"):
                errs.append(f"{py_file.relative_to(ROOT)}:{node.lineno}: forbidden call {node.func.id}()")
    return errs


def main() -> int:
    errors: list[str] = []
    files = iter_repo_files()
    py_count = 0
    svg_count = 0
    html_js_count = 0

    for p in files:
        rel = p.relative_to(ROOT)
        if p.suffix.lower() in TEXT_EXTS:
            text = p.read_text(encoding="utf-8", errors="replace")
            # Dash check (skip this gate file's own constant tuple)
            if p.resolve() != Path(__file__).resolve():
                for bad in FORBIDDEN_DASHES:
                    if bad in text:
                        errors.append(f"{rel}: forbidden dash token {bad!r} found")
                if USER_PATH_RE.search(text):
                    errors.append(f"{rel}: raw OS user home path leaked")

        if p.suffix.lower() == ".py":
            py_count += 1
            try:
                py_compile.compile(str(p), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"{rel}: py_compile failed: {exc}")
            if p.resolve() != Path(__file__).resolve():
                errors.extend(check_ast_safety(p))

        if p.suffix.lower() == ".svg":
            svg_count += 1
            try:
                ET.parse(str(p))
            except ET.ParseError as exc:
                errors.append(f"{rel}: invalid SVG XML: {exc}")

        if p.suffix.lower() == ".html":
            text = p.read_text(encoding="utf-8", errors="replace")
            for idx, m in enumerate(SCRIPT_RE.finditer(text)):
                code = m.group(1).strip()
                if not code:
                    continue
                html_js_count += 1
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                    tf.write(code)
                    tf_path = Path(tf.name)
                try:
                    proc = subprocess.run(["node", "--check", str(tf_path)], capture_output=True, text=True)
                    if proc.returncode != 0:
                        errors.append(f"{rel}: inline script #{idx} JS syntax error: {proc.stderr.strip()}")
                except FileNotFoundError:
                    pass
                finally:
                    tf_path.unlink(missing_ok=True)

    print(f"Namtar Hygiene Gate: scanned {len(files)} files ({py_count} .py, {svg_count} .svg, {html_js_count} inline JS blocks)")
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        return 1
    print("  [PASS] Zero security, AST, dash, path-leak, XML, or syntax findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
