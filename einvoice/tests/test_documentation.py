import argparse
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SPEC = ROOT / "docs/superpowers/specs/2026-06-04-classification-architecture-design.md"
RUNBOOKS_DIR = ROOT / "docs/runbooks"


def test_agents_md_names_the_specs_current_revision():
    if not SPEC.exists():
        pytest.skip("the public release carries no architecture design, only docs/architecture.md")
    spec = SPEC.read_text(encoding="utf-8")
    match = re.search(r"^\*\*Status:\*\* Revision (\d+)", spec, flags=re.MULTILINE)
    assert match, "the spec's status line no longer states a revision number"

    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    agents_match = re.search(r"It is at Revision (\d+)", agents)
    assert agents_match, "AGENTS.md no longer states which revision the spec is at"

    assert agents_match.group(1) == match.group(1)


def test_the_readme_orients_a_new_reader():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for pointer in (
        "AGENTS.md",
        "docs/architecture.md",
        "python -m einvoice",
        "compose.yaml",
        "docs/runbooks/container-deployment.md",
        "docs/runbooks/dashboard.md",
        "docs/runbooks/postgres-local-development.md",
        "docs/runbooks/reference-data-changes.md",
    ):
        assert pointer in readme, f"README does not point at {pointer}"

    for path in (
        "AGENTS.md",
        "docs/architecture.md",
        "compose.yaml",
        "docs/runbooks/container-deployment.md",
        "docs/runbooks/dashboard.md",
        "docs/runbooks/postgres-local-development.md",
        "docs/runbooks/reference-data-changes.md",
    ):
        assert (ROOT / path).exists(), f"README points at {path}, which does not exist"


def _leaf_commands(parser: argparse.ArgumentParser, prefix: str = "") -> list[str]:
    group = parser._subparsers
    action = (
        next(
            (a for a in group._group_actions if isinstance(a, argparse._SubParsersAction)),
            None,
        )
        if group
        else None
    )
    if action is None or not action.choices:
        return [prefix]
    return [
        leaf
        for name, sub in action.choices.items()
        for leaf in _leaf_commands(sub, f"{prefix} {name}".strip())
    ]


def _fenced_code_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    in_block = False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            if in_block:
                blocks.append("\n".join(current))
                current = []
            in_block = not in_block
            continue
        if in_block:
            current.append(line)
    return blocks


_EINVOICE_COMMAND = re.compile(
    r"(?<![\w./-])einvoice(?::[\w.$-]+)?[ \t]+([a-z][\w-]*(?:[ \t]+[a-z][\w-]*)?)"
)


def _einvoice_commands_shown(text: str) -> set[str]:
    shown: set[str] = set()
    for block in _fenced_code_blocks(text):
        for line in block.split("\n"):
            for match in _EINVOICE_COMMAND.finditer(line):
                shown.add(match.group(1))
    return shown


_BUNDLE_VERSION = re.compile(r"\b(?:lr-ovr|svc-cal)-\d+-\d{8}-[0-9a-f]{8}\b")


def _current_tier1_bundle_version() -> str:
    if not (ROOT / "models" / "tier1").is_dir():
        pytest.skip("the public release carries no committed models")
    bundle_dirs = sorted(p for p in (ROOT / "models" / "tier1").iterdir() if p.is_dir())
    assert len(bundle_dirs) == 1, (
        "expected exactly one committed tier-1 bundle under models/tier1/, found "
        f"{[p.name for p in bundle_dirs]} - the guards below assume a single bundle"
    )
    manifest = json.loads((bundle_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    return manifest["version"]


def test_every_runbook_names_the_bundle_that_is_actually_committed():
    current = _current_tier1_bundle_version()

    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        shown = {
            match.group(0)
            for block in _fenced_code_blocks(path.read_text(encoding="utf-8"))
            for match in _BUNDLE_VERSION.finditer(block)
        }
        stale = shown - {current}
        assert not stale, (
            f"{path.name} shows bundle version(s) {sorted(stale)} in a "
            f"command or its output, but models/tier1/ actually holds {current!r} - update the "
            "runbook's examples to the current version"
        )


_INDEX_VERSION = re.compile(r"\btier2-index-\d+-\d{8}-[0-9a-f]{8}\b")


def _current_tier2_index_version() -> str:
    if not (ROOT / "models" / "tier2").is_dir():
        pytest.skip("the public release carries no committed models")
    index_dirs = sorted(p for p in (ROOT / "models" / "tier2").iterdir() if p.is_dir())
    assert len(index_dirs) == 1, (
        "expected exactly one committed tier-2 index under models/tier2/, found "
        f"{[p.name for p in index_dirs]} - the guard below reads a single index"
    )
    manifest = json.loads((index_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    return manifest["version"]


def test_every_runbook_names_the_index_that_is_actually_committed():
    current = _current_tier2_index_version()

    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        shown = {
            match.group(0)
            for block in _fenced_code_blocks(path.read_text(encoding="utf-8"))
            for match in _INDEX_VERSION.finditer(block)
        }
        stale = shown - {current}
        assert not stale, (
            f"{path.name} shows index version(s) {sorted(stale)} in a command or "
            f"its output, but models/tier2/ actually holds {current!r} - update the "
            "runbook's examples to the current version"
        )


def test_the_tracker_names_the_bundle_that_is_actually_committed():
    path = ROOT / "docs" / "superpowers" / "plans" / "README.md"
    if not path.exists():
        pytest.skip("the public release carries no sub-project tracker")
    current = _current_tier1_bundle_version()
    tracker = path.read_text(encoding="utf-8")

    match = re.search(r"Measured on bundle `([^`]+)`", tracker)
    assert match, (
        "docs/superpowers/plans/README.md no longer names the bundle its tier-1 metrics were measured on"
    )
    assert match.group(1) == current, (
        f"docs/superpowers/plans/README.md says its tier-1 metrics were measured on "
        f"{match.group(1)!r}, but models/tier1/ actually holds {current!r}"
    )


def test_every_command_a_runbook_shows_is_one_the_cli_has():
    from einvoice.cli import HANDLERS

    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for shown in sorted(_einvoice_commands_shown(text)):
            words = shown.split()
            candidates = [" ".join(words[:n]) for n in range(len(words), 0, -1)]
            assert any(c in HANDLERS for c in candidates), (
                f"{path.name} shows `einvoice {shown}` in a fenced block, "
                "which HANDLERS has no entry for"
            )


_NOT_BUILT_CUE = re.compile(r"\b(?:is|are)\s+not\s+built\b")

_NONE_OF_CUE = re.compile(r"\bNone of\b")
_EXIST_IN_HANDLERS_CUE = re.compile(r"exist(?:s)? in `HANDLERS`")

_COMMAND_NAME = re.compile(r"`([a-z][a-z-]*(?: [a-z][a-z-]*)?)`")


def _unbuilt_command_claims(text: str) -> set[str]:
    claims: set[str] = set()
    for line in text.split("\n"):
        cue = _NOT_BUILT_CUE.search(line)
        if cue:
            zone = line[: cue.start()]
        else:
            none_of = _NONE_OF_CUE.search(line)
            handlers = _EXIST_IN_HANDLERS_CUE.search(line)
            if not (none_of and handlers and none_of.end() < handlers.start()):
                continue
            zone = line[none_of.end() : handlers.start()]
        claims.update(_COMMAND_NAME.findall(zone))
    return claims


def _absent_from_handlers(name: str, handlers) -> bool:
    if name in handlers:
        return False
    return not any(key.startswith(name + " ") for key in handlers)


def test_a_command_a_runbook_calls_unbuilt_is_still_unbuilt():
    from einvoice.cli import HANDLERS

    claims: set[str] = set()
    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        claims |= _unbuilt_command_claims(path.read_text(encoding="utf-8"))

    assert claims, (
        "no runbook claims a command is unbuilt - has the wording this test parses changed?"
    )
    for name in sorted(claims):
        assert _absent_from_handlers(name, HANDLERS), (
            f"a runbook says `{name}` is not built, but HANDLERS now has it "
            "(or a subcommand of it) - correct the runbook in this same change"
        )


def test_every_runbook_is_listed_in_the_index():
    readme_path = RUNBOOKS_DIR / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", readme)

    runbooks = {p.name for p in RUNBOOKS_DIR.glob("*.md") if p != readme_path}
    linked_targets = {target for _, target in links}
    for name in sorted(runbooks):
        assert name in linked_targets, (
            f"{name} exists but is not linked from docs/runbooks/README.md"
        )

    for _, target in links:
        if target.startswith(("http://", "https://", "#")):
            continue
        assert (RUNBOOKS_DIR / target).exists(), (
            f"README.md links to {target!r}, which does not exist"
        )


def test_the_deployment_runbook_never_mentions_the_retired_path():
    text = (RUNBOOKS_DIR / "container-deployment.md").read_text(encoding="utf-8")
    for retired in ("systemd", "/usr/local/bin/einvoice", "/etc/einvoice/env", "einvoice_models"):
        assert retired not in text, f"container-deployment.md still mentions {retired}"


def test_no_runbook_mentions_the_retired_path():
    for path in sorted(RUNBOOKS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for retired in ("deploy/onprem", "/etc/einvoice/env", "einvoice_models:/models"):
            assert retired not in text, f"{path.name} still mentions {retired}"


def test_the_walkthrough_script_runs_only_commands_the_walkthrough_shows():
    runbook = (RUNBOOKS_DIR / "end-to-end-walkthrough.md").read_text(encoding="utf-8")
    script = (ROOT / "deploy" / "demo" / "walkthrough.sh").read_text(encoding="utf-8")

    in_script = {match.group(1) for match in _EINVOICE_COMMAND.finditer(script)}
    shown = _einvoice_commands_shown(runbook)

    assert in_script, "the script runs no einvoice command - has its shape changed?"
    assert in_script <= shown, (
        f"deploy/demo/walkthrough.sh runs {sorted(in_script - shown)}, which "
        "docs/runbooks/end-to-end-walkthrough.md does not show"
    )


def test_the_walkthrough_script_starts_no_job_by_hand():
    script = (ROOT / "deploy" / "demo" / "walkthrough.sh").read_text(encoding="utf-8")
    in_script = {match.group(1) for match in _EINVOICE_COMMAND.finditer(script)}
    for job in ("ingest", "classify", "tier3 run", "output", "janitor", "migrate"):
        assert job not in in_script, f"walkthrough.sh runs `einvoice {job}` by hand"


def test_the_walkthrough_script_does_not_build_an_index():
    script = (ROOT / "deploy" / "demo" / "walkthrough.sh").read_text(encoding="utf-8")

    in_script = {match.group(1) for match in _EINVOICE_COMMAND.finditer(script)}
    assert "tier2 build" not in in_script


def test_every_handler_has_a_parser_and_every_parser_has_a_handler():
    from einvoice.cli import HANDLERS, build_parser

    assert set(_leaf_commands(build_parser())) == set(HANDLERS)


GUIDE_DIRS = (
    "einvoice",
    "einvoice/llm",
    "einvoice/adapters",
    "einvoice/adapters/postgres",
    "thresholds",
    "taxonomy",
    "training",
    "preprocessor",
    "deploy",
    "profiles",
    "profiles/example/fixtures",
    "labeling",
    "einvoice/export",
)

ROOT_GUIDE_BUDGET = 30_000
AREA_GUIDE_BUDGET = 40_000


def test_the_root_guide_maps_every_area_guide():
    root = (ROOT / "AGENTS.md").read_text(encoding="utf-8")

    heading = "## Where the rest of this guide lives"
    assert heading in root, "the root guide has no map section"
    after = root.split(heading, 1)[1]
    the_map = after.split("\n## ", 1)[0]

    for directory in GUIDE_DIRS:
        guide = f"{directory}/AGENTS.md"
        assert (ROOT / guide).exists(), f"{guide} is missing"
        assert guide in the_map, f"the root guide's map does not name {guide}"

    for named in re.findall(r"`([\w/.-]+/AGENTS\.md)`", the_map):
        assert (ROOT / named).exists(), f"the root map names {named}, which does not exist"


def test_no_directory_carries_a_claude_md():
    tracked = subprocess.run(
        ["git", "ls-files", "--", "CLAUDE.md", "**/CLAUDE.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert tracked == [], f"Claude Code reads AGENTS.md directly; remove {tracked}"


def test_no_guide_outgrows_its_budget():
    root_size = (ROOT / "AGENTS.md").stat().st_size
    assert root_size <= ROOT_GUIDE_BUDGET, (
        f"AGENTS.md is {root_size:,} bytes, over the {ROOT_GUIDE_BUDGET:,} budget. "
        f"It is loaded into every session; move a section to the area guide that "
        f"owns it, or promote a cluster to a skill."
    )

    for directory in GUIDE_DIRS:
        guide = ROOT / directory / "AGENTS.md"
        size = guide.stat().st_size
        assert size <= AREA_GUIDE_BUDGET, (
            f"{directory}/AGENTS.md is {size:,} bytes, over the "
            f"{AREA_GUIDE_BUDGET:,} budget. Check `.claude/lessons-report.py` for a "
            f"cluster in this area that is due to become a skill."
        )
