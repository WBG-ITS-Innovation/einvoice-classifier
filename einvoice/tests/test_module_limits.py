from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_LINES = 600
COMPLEXITY_CODES = ("C901", "PLR0911", "PLR0912", "PLR0915")
_TEST_PATH = re.compile(r"(^|/)tests/|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$")
_NOQA = re.compile(r"#\s*noqa:\s*(?P<codes>[A-Z0-9, ]+)")


def _tracked_python() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [path for path in out.stdout.split() if not (ROOT / path).is_symlink()]


def is_test_path(path: str) -> bool:
    return _TEST_PATH.search(path) is not None


def too_long(paths: list[str], read: dict[str, str]) -> list[str]:
    return sorted(
        f"{path}: {read[path].count(chr(10))} lines"
        for path in paths
        if not is_test_path(path) and read[path].count("\n") > MAX_LINES
    )


def complexity_waivers(paths: list[str], read: dict[str, str]) -> list[str]:
    found = []
    for path in paths:
        for number, line in enumerate(read[path].splitlines(), start=1):
            match = _NOQA.search(line)
            if match is None:
                continue
            codes = {code.strip() for code in match["codes"].split(",")}
            if codes & set(COMPLEXITY_CODES):
                found.append(f"{path}:{number}")
    return found


def _read_all() -> tuple[list[str], dict[str, str]]:
    paths = _tracked_python()
    return paths, {path: (ROOT / path).read_text(encoding="utf-8") for path in paths}


def test_no_module_outside_the_tests_is_longer_than_the_limit() -> None:
    paths, read = _read_all()
    offenders = too_long(paths, read)
    assert offenders == [], (
        f"split these below {MAX_LINES} lines rather than raising the limit: {offenders}"
    )


def test_no_function_waives_the_complexity_rules() -> None:
    paths, read = _read_all()
    waivers = complexity_waivers(paths, read)
    assert waivers == [], (
        f"bring these under ruff's complexity limits instead of waiving them: {waivers}"
    )


def test_a_module_over_the_limit_is_found_and_a_test_module_is_not() -> None:
    long = "x = 1\n" * (MAX_LINES + 1)
    read = {"pkg/big.py": long, "pkg/tests/test_big.py": long, "pkg/ok.py": "x = 1\n"}
    assert too_long(list(read), read) == [f"pkg/big.py: {MAX_LINES + 1} lines"]


def test_a_complexity_waiver_is_found_beside_other_codes_and_others_are_not() -> None:
    marker = "# no" + "qa: "
    read = {
        "a.py": f"def f():  {marker}C901, PLR0912 - too long\n",
        "b.py": f"x = f'{{y}}'  {marker}S608 - a constant\n",
        "c.py": f"def g():  {marker}PLR0915\n",
    }
    assert complexity_waivers(list(read), read) == ["a.py:1", "c.py:1"]
