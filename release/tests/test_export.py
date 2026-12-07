import re
import subprocess
from pathlib import Path

import pytest

import release.export as module
from release.export import (
    HERE,
    PRIVATE_LISTS,
    excluded,
    export,
    findings,
    main,
    read_patterns,
    release_list,
    strip_private,
)


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    for command in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", "-C", str(root), *command], check=True)
    return root


@pytest.fixture
def lists(tmp_path, monkeypatch) -> Path:
    here = tmp_path / "tooling" / "release"
    (here / "private").mkdir(parents=True)
    (here / "exclude.txt").write_text("release/private/**\n", encoding="utf-8")
    (here / "banned.txt").write_text("/Users/[A-Za-z]\n", encoding="utf-8")
    (here / "private" / "exclude.txt").write_text("internal/**\n", encoding="utf-8")
    (here / "private" / "banned.txt").write_text("000000000042\n", encoding="utf-8")
    (here / "private" / "private-pointers.txt").write_text("codename\n", encoding="utf-8")
    monkeypatch.setattr(module, "HERE", here)
    return here


def test_a_double_star_pattern_excludes_a_whole_tree_and_nothing_beside_it():
    assert excluded(".claude/lessons.jsonl", [".claude/**"])
    assert excluded("experiments/a/b/run.sh", ["experiments/**"])
    assert not excluded("experimental.md", ["experiments/**"])
    assert not excluded("docs/runbooks/a.md", ["docs/superpowers/plans/**"])


def test_export_writes_committed_files_and_leaves_out_excluded_and_uncommitted_ones(tmp_path):
    root = _repo(tmp_path, {"keep.md": "x\n", "drop/a.txt": "y\n"})
    (root / "uncommitted.txt").write_text("z\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    assert export(root, "HEAD", out, ["drop/**"]) == ["keep.md"]
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["keep.md"]


def test_export_refuses_a_directory_that_already_holds_files(tmp_path):
    root = _repo(tmp_path, {"keep.md": "x\n"})
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.md").write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not empty"):
        export(root, "HEAD", out, [])


def _found(tmp_path, files: dict[str, str], banned=()):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return [(f.path, f.line, f.reason) for f in findings(tmp_path, sorted(files), list(banned))]


def test_a_banned_marker_is_reported_with_its_line(tmp_path):
    assert _found(tmp_path, {"a.py": "ok\nPATH = '/secret/data'\n"}, ["/secret/"]) == [
        ("a.py", 2, "banned marker '/secret/'")
    ]


@pytest.mark.parametrize("domain", ["ruritania.com", "ruritania.zz", "tax.gov.zz"])
def test_an_unlisted_email_is_reported_and_a_listed_domain_is_not(tmp_path, domain):
    address = f"ana.perez@{domain}"
    assert _found(tmp_path, {"a.md": f"write to office@worldbankgroup.org or {address}\n"}) == [
        ("a.md", 1, f"email address {address!r}")
    ]


def test_a_relative_link_to_a_missing_file_is_reported_and_others_are_not(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "there.md").write_text("x\n", encoding="utf-8")
    text = "[a](there.md) [b](there.md#part) [c](gone.md) [d](https://example.org/x) [e](#local)\n"
    assert _found(tmp_path, {"docs/index.md": text}) == [
        ("docs/index.md", 1, "broken link 'gone.md'")
    ]


def test_the_release_tooling_is_scanned_like_every_other_file(tmp_path):
    files = {"release/banned.txt": "000000000042\n", "release/export.py": "A = '000000000042'\n"}
    assert _found(tmp_path, files, ["000000000042"]) == [
        ("release/banned.txt", 1, "banned marker '000000000042'"),
        ("release/export.py", 1, "banned marker '000000000042'"),
    ]


def test_main_fails_when_a_problem_remains(tmp_path, capsys, lists):
    root = _repo(tmp_path, {"README.md": "see [x](missing.md)\n"})
    assert main(["--root", str(root), "--out", str(tmp_path / "out")]) == 1
    assert "README.md:1: broken link 'missing.md'" in capsys.readouterr().err


def test_main_enforces_the_private_lists_and_publishes_none_of_them(tmp_path, capsys, lists):
    root = _repo(
        tmp_path,
        {
            "release/private/banned.txt": "000000000042\n",
            "internal/plan.md": "codename\n",
            "deploy.py": "ACCOUNT = '000000000042'\n",
            "guide.md": "the codename\n",
        },
    )
    out = tmp_path / "out"
    assert main(["--root", str(root), "--out", str(out)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        "deploy.py:1: banned marker '000000000042'",
        "guide.md:1: private pointer 'codename'",
    ]
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["deploy.py", "guide.md"]


def test_a_private_list_the_exclusions_stop_covering_is_refused_by_its_own_marker(
    tmp_path, capsys, lists
):
    (lists / "exclude.txt").write_text("", encoding="utf-8")
    root = _repo(tmp_path, {"release/private/banned.txt": "000000000042\n"})
    assert main(["--root", str(root), "--out", str(tmp_path / "out")]) == 1
    assert "release/private/banned.txt:1: banned marker" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["banned.txt", "exclude.txt", "private-pointers.txt"])
@pytest.mark.parametrize("state", ["missing", "blank"])
def test_main_refuses_to_write_anything_without_every_private_list(tmp_path, lists, name, state):
    if state == "missing":
        (lists / "private" / name).unlink()
    else:
        (lists / "private" / name).write_text("\n  \n", encoding="utf-8")
    root = _repo(tmp_path, {"README.md": "clean\n"})
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=rf"release/private/{re.escape(name)} is missing or empty"):
        main(["--root", str(root), "--out", str(out)])
    assert not out.exists()


def test_the_shipped_lists_parse_and_keep_the_private_ones_out():
    patterns = read_patterns(HERE / "exclude.txt")
    assert all(excluded(f"release/private/{name}", patterns) for name in PRIVATE_LISTS)
    assert not excluded("einvoice/cascade.py", patterns)
    assert read_patterns(HERE / "banned.txt")


def test_the_private_lists_exclude_the_agent_ledger():
    if not (HERE / "private").is_dir():
        pytest.skip("the public release carries no private lists")
    assert all(read_patterns(HERE / "private" / name) for name in PRIVATE_LISTS)
    assert excluded(".claude/lessons.jsonl", release_list("exclude.txt"))
    assert not excluded("einvoice/cascade.py", release_list("exclude.txt"))


@pytest.mark.parametrize(
    "path", ["data/corpus/frame.jsonl", "data/corpus/runs/r/calls/0001.json", "data/extract.txt"]
)
def test_the_private_data_directory_is_ignored_by_the_tracked_rules_whatever_the_file_type(
    tmp_path, path
):
    root = _repo(tmp_path, {".gitignore": (HERE.parent / ".gitignore").read_text(encoding="utf-8")})
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path], cwd=root, check=False
    )
    assert result.returncode == 0, (
        f"{path} is not ignored by .gitignore, so a git add -A in a fresh clone would commit it"
    )


def test_a_pack_keeps_itself_and_its_markers_out_through_its_own_release_lists(
    tmp_path, monkeypatch
):
    (tmp_path / "release").mkdir()
    (tmp_path / "release" / "exclude.txt").write_text("models/**\n", encoding="utf-8")
    (tmp_path / "release" / "banned.txt").write_text("/Users/[A-Za-z]\n", encoding="utf-8")
    lists = tmp_path / "profiles" / "xx" / "release"
    lists.mkdir(parents=True)
    (lists / "exclude.txt").write_text("profiles/xx/**\n", encoding="utf-8")
    (lists / "banned.txt").write_text("(?i)ruritania\n", encoding="utf-8")
    monkeypatch.setattr(module, "HERE", tmp_path / "release")

    assert module.release_list("exclude.txt") == ["models/**", "profiles/xx/**"]
    assert module.release_list("banned.txt") == ["/Users/[A-Za-z]", "(?i)ruritania"]
    assert excluded("profiles/xx/release/banned.txt", module.release_list("exclude.txt"))


PRIVATE_GUIDE = (
    "# Guide\n\nPublic.\n\n<!-- private -->\nInternal.\n\nMore internal.\n<!-- /private -->\n"
    "\nAlso public.\n"
)


def test_a_private_block_is_stripped_from_exported_markdown_with_the_blank_line_after_it(
    tmp_path,
):
    root = _repo(
        tmp_path,
        {"AGENTS.md": PRIVATE_GUIDE, "a/AGENTS.md": PRIVATE_GUIDE, "note.txt": PRIVATE_GUIDE},
    )
    out = tmp_path / "out"
    out.mkdir()
    export(root, "HEAD", out, [])
    public = "# Guide\n\nPublic.\n\nAlso public.\n"
    assert (out / "AGENTS.md").read_text(encoding="utf-8") == public
    assert (out / "a" / "AGENTS.md").read_text(encoding="utf-8") == public
    assert (out / "note.txt").read_text(encoding="utf-8") == PRIVATE_GUIDE


def test_strip_private_handles_a_block_at_either_end_and_several_blocks():
    block = "<!-- private -->\nx\n<!-- /private -->\n"
    assert strip_private(f"{block}\nkept\n") == "kept\n"
    assert strip_private(f"kept\n\n{block}") == "kept\n\n"
    assert strip_private(f"a\n{block}b\n{block}c\n") == "a\nb\nc\n"


@pytest.mark.parametrize(
    "text",
    [
        "a\n<!-- private -->\nsecret\n",
        "a\n<!-- /private -->\nb\n",
        "<!-- private -->\n<!-- private -->\nx\n<!-- /private -->\n",
    ],
)
def test_an_unbalanced_private_block_is_left_whole_and_reported(tmp_path, text):
    assert strip_private(text) == text
    found = _found(tmp_path, {"AGENTS.md": text})
    assert found
    assert {reason for _, _, reason in found} == {"unmatched private-block marker"}


def test_a_private_pointer_is_reported_in_markdown_only_including_the_release_guide(tmp_path):
    files = {
        "AGENTS.md": "see the codename\n",
        "release/AGENTS.md": "see the codename\n",
        "code.py": "codename = 1\n",
        "release/notes.txt": "codename\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    found = findings(tmp_path, sorted(files), [], [r"\bcodename\b"])
    assert [(f.path, f.line, f.reason) for f in found] == [
        ("AGENTS.md", 1, r"private pointer '\\bcodename\\b'"),
        ("release/AGENTS.md", 1, r"private pointer '\\bcodename\\b'"),
    ]


def test_every_tracked_markdown_file_strips_to_a_public_copy_with_no_private_pointer():
    root = HERE.parent
    tracked = subprocess.run(
        ["git", "ls-files", "--", "*.md"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split()
    patterns = release_list("exclude.txt")
    rules = [
        re.compile(pattern)
        for pattern in release_list("private-pointers.txt") + release_list("banned.txt")
    ]
    leaks = [
        (name, rule.pattern)
        for name in tracked
        if not excluded(name, patterns)
        for rule in rules
        if rule.search(strip_private((root / name).read_text(encoding="utf-8")))
    ]
    assert leaks == []


def test_no_published_file_carries_a_banned_marker():
    root = HERE.parent
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    patterns = release_list("exclude.txt")
    published = [
        name
        for name in tracked
        if name and not name.endswith(".md") and not excluded(name, patterns)
    ]
    assert published
    assert findings(root, published, release_list("banned.txt")) == []
