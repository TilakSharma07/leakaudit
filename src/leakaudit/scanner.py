"""Walk a path, dispatch the rules, collect Findings."""
from __future__ import annotations

import json
import pathlib

from .env_rules import check_environment, check_notebook, notebook_code
from .rules import Finding, analyse_source

SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".ipynb_checkpoints", "node_modules",
    ".venv", "venv", "env", ".env", ".tox", ".mypy_cache", ".pytest_cache",
    "site-packages", "build", "dist", ".eggs",
}


def _walk(root: pathlib.Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix in {".py", ".ipynb"}:
            yield p


def scan(target: str | pathlib.Path) -> list[Finding]:
    """Scan a file or directory. Returns findings sorted by severity then path."""
    root = pathlib.Path(target).resolve()
    findings: list[Finding] = []

    files = [root] if root.is_file() else list(_walk(root))
    base = root.parent if root.is_file() else root

    for f in files:
        rel = str(f.relative_to(base))
        if f.suffix == ".py":
            findings += analyse_source(f.read_text(errors="replace"), rel)
        else:
            try:
                nb = json.loads(f.read_text(errors="replace"))
            except json.JSONDecodeError:
                findings.append(Finding("LK000", "low", rel, 0,
                                        "notebook is not valid JSON; skipped"))
                continue
            findings += check_notebook(nb, rel)
            for i, src in enumerate(notebook_code(nb), start=1):
                clean = "\n".join(
                    "" if ln.lstrip().startswith(("!", "%")) else ln
                    for ln in src.splitlines()
                )
                findings += [
                    Finding(x.rule, x.severity, f"{rel}#cell{i}", x.line, x.message, x.hint)
                    for x in analyse_source(clean, rel)
                    if x.rule != "LK000"   # cell-level syntax noise from magics
                ]

    if root.is_dir():
        findings += check_environment(root)

    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda x: (order.get(x.severity, 3), x.path, x.line, x.rule))
    return findings
