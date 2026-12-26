"""Run the code-quality checks and print a short summary.

Checks:
  ruff check   PEP 8 style, import order, naming, docstrings and missing type hints
  ruff format  code layout (the Black-compatible style)
  mypy         type hints, checked for consistency

Usage, from the project root:
    python scripts/check_quality.py                    summary
    python scripts/check_quality.py --details out.txt  also write every problem to a file
    python scripts/check_quality.py --tests            also run the unit tests
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MYPY_LINE = re.compile(r"^(?P<file>.+?):(?P<line>\d+): error: (?P<message>.*)$")


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command in the project root and capture its output."""
    return subprocess.run(
        [sys.executable, "-m", *command], cwd=ROOT, capture_output=True, text=True, check=False
    )


def short_path(name: str) -> str:
    """Show a path relative to the project root when possible."""
    try:
        return str(Path(name).resolve().relative_to(ROOT))
    except ValueError:
        return name


def ruff_problems() -> list[dict[str, str]]:
    """Return the problems found by `ruff check` as simple dictionaries."""
    result = run(["ruff", "check", ".", "--output-format=json"])
    try:
        items = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        raise SystemExit(
            f"ruff did not run correctly:\n{result.stdout}\n{result.stderr}"
        ) from None
    return [
        {
            "file": short_path(item["filename"]),
            "line": str(item["location"]["row"]),
            "code": item["code"] or "syntax",
            "message": item["message"],
        }
        for item in items
    ]


def mypy_problems() -> list[dict[str, str]]:
    """Return the problems found by mypy as simple dictionaries."""
    result = run(["mypy", "--no-error-summary", "--no-pretty"])
    problems = []
    for line in result.stdout.splitlines():
        match = MYPY_LINE.match(line)
        if match:
            problems.append(
                {
                    "file": short_path(match["file"]),
                    "line": match["line"],
                    "code": "mypy",
                    "message": match["message"],
                }
            )
    return problems


def format_problems() -> list[str]:
    """Return the files that `ruff format` would change.

    Older ruff versions print "Would reformat: <file>". Newer ones print
    "unformatted: File would be reformatted" followed by " --> <file>:<row>:<column>".
    """
    result = run(["ruff", "format", "--check", "."])
    files = set()
    for line in (result.stdout + result.stderr).splitlines():
        text = line.strip()
        if text.startswith("Would reformat: "):
            files.add(short_path(text.removeprefix("Would reformat: ")))
        elif text.startswith("--> "):
            files.add(short_path(re.sub(r":\d+:\d+$", "", text.removeprefix("--> "))))
    return sorted(files)


def print_breakdown(title: str, problems: list[dict[str, str]]) -> None:
    """Print the problems per file and per rule."""
    if not problems:
        return
    print(f"\n{title}: problems per file")
    for name, count in Counter(p["file"] for p in problems).most_common(25):
        print(f"  {count:4d}  {name}")
    print(f"{title}: most common rules")
    for code, count in Counter(p["code"] for p in problems).most_common(12):
        print(f"  {count:4d}  {code}")


def main() -> int:
    """Run the checks, print the summary and return 0 only when everything is clean."""
    parser = argparse.ArgumentParser(description="Run the code-quality checks.")
    parser.add_argument("--details", metavar="FILE", help="write every problem to this file")
    parser.add_argument("--tests", action="store_true", help="also run the unit tests")
    args = parser.parse_args()

    style = ruff_problems()
    types = mypy_problems()
    layout = format_problems()

    print("Code-quality summary")
    print(f"  ruff check   {len(style):4d} problems in {len({p['file'] for p in style})} files")
    print(f"  ruff format  {len(layout):4d} files would be reformatted")
    print(f"  mypy         {len(types):4d} problems in {len({p['file'] for p in types})} files")
    print_breakdown("ruff check", style)
    print_breakdown("mypy", types)

    failed = bool(style or types or layout)
    if args.tests:
        result = run(["pytest", "-q", "--no-header", "-p", "no:cacheprovider"])
        print("\nTests: " + (result.stdout.strip().splitlines() or ["no output"])[-1])
        failed = failed or result.returncode != 0

    if args.details:
        lines = [f"{p['file']}:{p['line']}: {p['code']} {p['message']}" for p in style + types]
        lines += [f"{name}: would be reformatted" for name in layout]
        Path(args.details).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nEvery problem was written to {args.details}")

    print("\nAll checks passed." if not failed else "\nSome checks failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
