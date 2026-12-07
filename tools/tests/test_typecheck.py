from __future__ import annotations

from pathlib import Path

from tools.typecheck import (
    CONFIG,
    STRICT_FLAGS,
    Drift,
    checked_roots,
    compare,
    is_strict,
    module_of,
    normalize,
    not_strict,
    read_baseline,
    strict_patterns,
    unused_sections,
    write_baseline,
)

_STRICT_BODY = "".join(f"{flag} = True\n" for flag in STRICT_FLAGS)

_CONFIG = (
    "[mypy]\nfiles = einvoice, tools\n\n"
    f"[mypy-tools.*,einvoice.ports.*,einvoice.worker]\n{_STRICT_BODY}\n"
    "[mypy-einvoice.loose]\ndisallow_untyped_defs = True\n"
)


def test_normalize_keeps_errors_without_line_numbers_and_drops_notes() -> None:
    output = (
        "einvoice/a.py:12: error: Incompatible types in assignment  [assignment]\n"
        'einvoice/a.py:40:7: error: Name "x" already defined on line 3  [no-redef]\n'
        "einvoice/a.py:41: note: By default the bodies of untyped functions are not checked\n"
        "Found 2 errors in 1 file (checked 1 source file)\n"
    )
    assert normalize(output) == [
        "einvoice/a.py: [assignment] Incompatible types in assignment",
        'einvoice/a.py: [no-redef] Name "x" already defined on line N',
    ]


def test_a_moved_error_is_not_drift_but_a_second_copy_is() -> None:
    baseline = ["a.py: [assignment] x"]
    assert compare(["a.py: [assignment] x"], baseline).clean
    assert compare(["a.py: [assignment] x", "a.py: [assignment] x"], baseline) == Drift(
        new=("a.py: [assignment] x",), gone=()
    )


def test_a_fixed_error_is_drift_so_the_baseline_must_shrink_with_it() -> None:
    assert compare([], ["a.py: [assignment] x"]) == Drift(new=(), gone=("a.py: [assignment] x",))


def test_the_baseline_round_trips_sorted(tmp_path: Path) -> None:
    path = tmp_path / "baseline.txt"
    write_baseline(path, ["b.py: [misc] y", "a.py: [misc] x"])
    assert read_baseline(path) == ["a.py: [misc] x", "b.py: [misc] y"]
    assert read_baseline(tmp_path / "missing.txt") == []


def test_only_a_section_carrying_every_strict_flag_is_the_strict_list() -> None:
    assert strict_patterns(_CONFIG) == ("tools.*", "einvoice.ports.*", "einvoice.worker")
    assert checked_roots(_CONFIG) == ("einvoice", "tools")


def test_a_pattern_after_a_comma_and_a_space_is_not_strict_because_mypy_does_not_strip_it() -> None:
    config = f"[mypy]\nfiles = einvoice\n\n[mypy-tools.*, einvoice.ports.*]\n{_STRICT_BODY}"
    assert not_strict(["einvoice/ports/cache.py"], config) == ["einvoice/ports/cache.py"]


def test_module_names_follow_the_path() -> None:
    assert module_of("einvoice/ports/cache.py") == "einvoice.ports.cache"
    assert module_of("einvoice/ports/__init__.py") == "einvoice.ports"


def test_a_wildcard_covers_the_package_and_everything_under_it() -> None:
    patterns = ("einvoice.ports.*", "einvoice.worker")
    assert is_strict("einvoice.ports", patterns)
    assert is_strict("einvoice.ports.cache", patterns)
    assert is_strict("einvoice.worker", patterns)
    assert not is_strict("einvoice.portsx", patterns)
    assert not is_strict("einvoice.worker_extra", patterns)


def test_an_added_module_off_the_strict_list_is_refused() -> None:
    added = [
        "einvoice/ports/cache.py",
        "einvoice/loose.py",
        "experiments/script.py",
        "einvoice/AGENTS.md",
    ]
    assert not_strict(added, _CONFIG) == ["einvoice/loose.py"]


def test_every_package_declared_strict_is_on_the_real_strict_list() -> None:
    config = CONFIG.read_text(encoding="utf-8")
    assert (
        not_strict(
            [
                "tools/__init__.py",
                "tools/typecheck.py",
                "tools/tests/test_typecheck.py",
                "einvoice/ports/__init__.py",
                "einvoice/adapters/memory/__init__.py",
            ],
            config,
        )
        == []
    )


def test_a_section_mypy_reports_unused_is_found_so_the_check_can_refuse_it() -> None:
    output = (
        "einvoice/a.py:12: error: Incompatible types in assignment  [assignment]\n"
        "mypy.ini: note: unused section(s): [mypy- einvoice.ports.*], [mypy-no.such]\n"
    )
    assert unused_sections(output) == ["[mypy- einvoice.ports.*]", "[mypy-no.such]"]
    assert unused_sections("Success: no issues found in 3 source files\n") == []
