from __future__ import annotations

import argparse
import configparser
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "mypy.ini"
BASELINE = ROOT / "mypy-baseline.txt"

STRICT_FLAGS = (
    "disallow_untyped_defs",
    "disallow_incomplete_defs",
    "disallow_untyped_calls",
    "disallow_untyped_decorators",
    "disallow_any_generics",
    "disallow_subclassing_any",
    "check_untyped_defs",
    "warn_return_any",
    "warn_unused_ignores",
    "no_implicit_reexport",
    "strict_equality",
    "extra_checks",
)

_ERROR = re.compile(
    r"^(?P<path>[^:\n]+\.py):\d+(?::\d+)?: error: (?P<message>.*?)  \[(?P<code>[a-z0-9-]+)\]$"
)
_LINE_REFERENCE = re.compile(r"\bline \d+\b")
_UNUSED_SECTIONS = re.compile(r"note: unused section\(s\): (?P<sections>.+)$")


@dataclass(frozen=True)
class Drift:
    new: tuple[str, ...]
    gone: tuple[str, ...]

    @property
    def clean(self) -> bool:
        return not self.new and not self.gone


def normalize(output: str) -> list[str]:
    entries = []
    for line in output.splitlines():
        match = _ERROR.match(line.strip())
        if match is None:
            continue
        message = _LINE_REFERENCE.sub("line N", match["message"])
        entries.append(f"{match['path']}: [{match['code']}] {message}")
    return sorted(entries)


def unused_sections(output: str) -> list[str]:
    found: list[str] = []
    for line in output.splitlines():
        match = _UNUSED_SECTIONS.search(line.strip())
        if match is not None:
            found.extend(part.strip() for part in match["sections"].split(", [") if part.strip())
    return [part if part.startswith("[") else f"[{part}" for part in found]


def compare(current: Iterable[str], baseline: Iterable[str]) -> Drift:
    now, before = Counter(current), Counter(baseline)
    return Drift(
        new=tuple(sorted((now - before).elements())),
        gone=tuple(sorted((before - now).elements())),
    )


def read_baseline(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_baseline(path: Path, entries: Sequence[str]) -> None:
    path.write_text("".join(f"{entry}\n" for entry in sorted(entries)), encoding="utf-8")


def _config(text: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return parser


def checked_roots(config_text: str) -> tuple[str, ...]:
    files = _config(config_text).get("mypy", "files", fallback="")
    return tuple(part.strip().rstrip("/") for part in files.split(",") if part.strip())


def strict_patterns(config_text: str) -> tuple[str, ...]:
    parser = _config(config_text)
    patterns: list[str] = []
    for section in parser.sections():
        if not section.startswith("mypy-"):
            continue
        if all(parser.getboolean(section, flag, fallback=False) for flag in STRICT_FLAGS):
            patterns.extend(p for p in section[len("mypy-") :].split(",") if p)
    return tuple(patterns)


def module_of(path: str) -> str:
    parts = list(Path(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def is_strict(module: str, patterns: Iterable[str]) -> bool:
    for pattern in patterns:
        if pattern.endswith(".*"):
            prefix = pattern[:-2]
            if module == prefix or module.startswith(prefix + "."):
                return True
        elif module == pattern:
            return True
    return False


def not_strict(added: Iterable[str], config_text: str) -> list[str]:
    roots = checked_roots(config_text)
    patterns = strict_patterns(config_text)
    return sorted(
        path
        for path in added
        if path.endswith(".py")
        and any(path == root or path.startswith(root + "/") for root in roots)
        and not is_strict(module_of(path), patterns)
    )


def added_files(base: str) -> list[str]:
    result = subprocess.run(  # noqa: S603 - a fixed argv, no shell
        ["git", "diff", "--name-only", "--diff-filter=A", f"{base}...HEAD"],  # noqa: S607 - git from PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def run_mypy(python_executable: str | None) -> str:
    command = [sys.executable, "-m", "mypy", "--config-file", str(CONFIG), "--no-pretty"]
    if python_executable:
        command += ["--python-executable", python_executable]
    result = subprocess.run(  # noqa: S603 - a fixed argv, no shell
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode not in (0, 1):
        raise SystemExit(f"mypy did not run:\n{result.stdout}{result.stderr}")
    return result.stdout


def _report(drift: Drift) -> None:
    for entry in drift.new:
        print(f"new: {entry}")
    for entry in drift.gone:
        print(f"no longer produced, remove it from {BASELINE.name}: {entry}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.typecheck",
        description=(
            "Run mypy and compare its errors with mypy-baseline.txt, which may only shrink; "
            "with --base, also refuse an added module that is not on the strict list in mypy.ini."
        ),
    )
    parser.add_argument("command", choices=("check", "update"))
    parser.add_argument("--base", help="the ref whose added .py files must all be strict")
    parser.add_argument("--python-executable", help="the interpreter whose packages mypy reads")
    args = parser.parse_args(argv)

    output = run_mypy(args.python_executable)
    current = normalize(output)
    if args.command == "update":
        write_baseline(BASELINE, current)
        print(f"{BASELINE.name}: {len(current)} entries")
        return 0

    failed = False
    for section in unused_sections(output):
        print(f"{CONFIG.name} section matches no module, so mypy ignores it: {section}")
        failed = True
    drift = compare(current, read_baseline(BASELINE))
    if not drift.clean:
        _report(drift)
        failed = True
    if args.base:
        for path in not_strict(added_files(args.base), CONFIG.read_text(encoding="utf-8")):
            print(f"added module not on the strict list in {CONFIG.name}: {path}")
            failed = True
    if not failed:
        print(f"mypy matches {BASELINE.name} ({len(current)} entries)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
