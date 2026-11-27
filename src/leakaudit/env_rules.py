"""Repository-level rules: notebook hygiene and dependency pinning."""
from __future__ import annotations

import json
import pathlib
import re

from .rules import Finding

PIN_RE = re.compile(r"(==|@|\bgit\+.*@)")
SKIP_LINE = re.compile(r"^\s*(#|-r\s|--|$)")
PY_VERSION_RE = re.compile(r"python\s*[=><~]{1,2}\s*3\.\d+")


def notebook_code(nb: dict) -> list[str]:
    """Source of every code cell, in file order."""
    out = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", "")
            out.append("".join(src) if isinstance(src, list) else src)
    return out


def check_notebook(nb: dict, path: str) -> list[Finding]:
    """LK020-LK022: execution order, unpinned inline installs."""
    out: list[Finding] = []
    cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    counts = [c.get("execution_count") for c in cells]
    ran = [c for c in counts if isinstance(c, int)]

    if ran and ran != sorted(ran):
        out.append(Finding(
            "LK020", "high", path, 0,
            f"code cells were not executed top to bottom "
            f"(execution_count order: {ran[:12]}{' ...' if len(ran) > 12 else ''})",
            "The saved outputs cannot be reproduced by Run All. Restart the kernel, run "
            "every cell in order and re-save before sharing.",
        ))
    if ran and len(ran) < len([c for c in counts]):
        n_blank = len(counts) - len(ran)
        out.append(Finding(
            "LK021", "medium", path, 0,
            f"{n_blank} of {len(counts)} code cells were never executed",
            "Mixed executed and unexecuted cells mean the stored outputs come from a "
            "state the file does not describe.",
        ))
    for i, src in enumerate(notebook_code(nb), start=1):
        for line in src.splitlines():
            s = line.strip()
            if re.match(r"^[!%]\s*(pip|conda|mamba)\s+install", s) and not PIN_RE.search(s):
                out.append(Finding(
                    "LK022", "medium", path, i,
                    f"unpinned install in cell {i}: {s[:70]}",
                    "Pin the version (pkg==1.2.3); otherwise the notebook installs "
                    "whatever is current on the day it is run.",
                ))
    return out


def check_environment(root: pathlib.Path) -> list[Finding]:
    """LK030-LK032: dependency pinning and a declared interpreter version."""
    out: list[Finding] = []
    root = pathlib.Path(root)

    reqs = sorted(root.rglob("requirements*.txt"))
    for rq in reqs:
        loose = []
        for n, line in enumerate(rq.read_text(errors="replace").splitlines(), start=1):
            if SKIP_LINE.match(line):
                continue
            if not PIN_RE.search(line):
                loose.append((n, line.strip()))
        if loose:
            rel = str(rq.relative_to(root))
            shown = "; ".join(f"L{n} {t}" for n, t in loose[:5])
            more = f" (+{len(loose) - 5} more)" if len(loose) > 5 else ""
            out.append(Finding(
                "LK030", "high", rel, loose[0][0],
                f"{len(loose)} unpinned requirement(s): {shown}{more}",
                "Without == the same file installs different code next month. Pin exact "
                "versions, or ship a lock file.",
            ))

    env_files = list(root.rglob("environment.y*ml")) + list(root.rglob("conda*.y*ml"))
    lock_files = (list(root.rglob("*.lock")) + list(root.rglob("*lock.yml"))
                  + list(root.rglob("poetry.lock")) + list(root.rglob("uv.lock")))
    if not reqs and not env_files and not lock_files and not list(root.rglob("pyproject.toml")):
        out.append(Finding(
            "LK031", "high", ".", 0,
            "no requirements.txt, environment.yml, pyproject.toml or lock file found",
            "Nobody can rebuild the environment this code ran in.",
        ))

    declared = False
    for p in list(root.rglob(".python-version")) + list(root.rglob("runtime.txt")):
        declared = True
    for p in list(root.rglob("pyproject.toml")):
        if "requires-python" in p.read_text(errors="replace"):
            declared = True
    for p in env_files:
        if PY_VERSION_RE.search(p.read_text(errors="replace")):
            declared = True
    for p in root.rglob(".github/workflows/*.y*ml"):
        if "python-version" in p.read_text(errors="replace"):
            declared = True
    if not declared:
        out.append(Finding(
            "LK032", "medium", ".", 0,
            "no Python version is declared anywhere in the repository",
            "A CPython patch release can move model metrics on its own; declare the "
            "interpreter in pyproject.toml, environment.yml or .python-version.",
        ))
    return out
