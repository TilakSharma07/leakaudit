"""Command line entry point."""
from __future__ import annotations

import argparse
import pathlib
import sys

from . import __version__
from .report import to_json, to_markdown, to_text
from .scanner import scan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="leakaudit",
        description="Find data leakage and reproducibility defects in ML code, "
                    "scripts and Jupyter notebooks.",
    )
    p.add_argument("target", nargs="?", default=".",
                   help="file or directory to scan (default: current directory)")
    p.add_argument("-f", "--format", choices=["text", "markdown", "json"],
                   default="text", help="output format")
    p.add_argument("-o", "--output", help="write the report to this file")
    p.add_argument("--fail-on", choices=["high", "medium", "low", "never"],
                   default="high",
                   help="exit non-zero when a finding of this severity or worse "
                        "is present (default: high)")
    p.add_argument("--ignore", default="",
                   help="comma-separated rule ids to suppress, e.g. LK005,LK032")
    p.add_argument("--no-hints", action="store_true",
                   help="omit the remediation lines from text output")
    p.add_argument("--version", action="version", version=f"leakaudit {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = pathlib.Path(args.target)
    if not target.exists():
        print(f"leakaudit: no such file or directory: {target}", file=sys.stderr)
        return 2

    findings = scan(target)
    ignored = {r.strip().upper() for r in args.ignore.split(",") if r.strip()}
    if ignored:
        findings = [f for f in findings if f.rule not in ignored]

    name = str(target)
    if args.format == "markdown":
        text = to_markdown(findings, name)
    elif args.format == "json":
        text = to_json(findings, name)
    else:
        text = to_text(findings, name, show_hints=not args.no_hints)

    if args.output:
        pathlib.Path(args.output).write_text(text)
        print(f"wrote {args.output}")
    else:
        print(text)

    if args.fail_on == "never":
        return 0
    threshold = {"high": ["high"],
                 "medium": ["high", "medium"],
                 "low": ["high", "medium", "low"]}[args.fail_on]
    return 1 if any(f.severity in threshold for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
