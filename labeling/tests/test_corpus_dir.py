import subprocess

import pytest

from labeling.__main__ import main
from labeling.corpus_dir import CorpusDirError, corpus_dir, existing_corpus_dir


def git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def checkout_with_worktree(tmp_path):
    main_root = tmp_path / "main"
    main_root.mkdir()
    git(main_root, "init", "-q")
    git(main_root, "commit", "-q", "--allow-empty", "-m", "start")
    worktree = main_root / ".claude" / "worktrees" / "phase"
    git(main_root, "worktree", "add", "-q", "-b", "phase", str(worktree))
    return main_root.resolve(), worktree.resolve()


def test_the_setting_wins_over_the_checkout(tmp_path, checkout_with_worktree):
    _, worktree = checkout_with_worktree
    assert (
        corpus_dir({"EINVOICE_CORPUS_DIR": str(tmp_path / "elsewhere")}, worktree)
        == tmp_path / "elsewhere"
    )


def test_a_relative_or_home_setting_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert corpus_dir({"EINVOICE_CORPUS_DIR": "rel"}, tmp_path) == (tmp_path / "rel").resolve()
    assert (
        corpus_dir({"EINVOICE_CORPUS_DIR": "~/c"}, tmp_path) == (tmp_path / "home" / "c").resolve()
    )


def test_the_main_checkout_answers_for_itself(checkout_with_worktree):
    main_root, _ = checkout_with_worktree
    assert corpus_dir({}, main_root) == main_root / "data" / "corpus"


def test_a_worktree_resolves_to_the_main_checkout_not_its_own_root(checkout_with_worktree):
    main_root, worktree = checkout_with_worktree
    package = worktree / "labeling"
    package.mkdir()
    assert corpus_dir({}, worktree) == main_root / "data" / "corpus"
    assert corpus_dir({}, package) == main_root / "data" / "corpus"


def test_an_empty_setting_falls_back_to_the_checkout(checkout_with_worktree):
    main_root, worktree = checkout_with_worktree
    assert corpus_dir({"EINVOICE_CORPUS_DIR": "  "}, worktree) == main_root / "data" / "corpus"


def test_outside_any_checkout_with_no_setting_it_refuses(tmp_path):
    with pytest.raises(
        CorpusDirError, match=r"EINVOICE_CORPUS_DIR is not set and .* is not inside a git checkout"
    ):
        corpus_dir({}, tmp_path)


def test_a_missing_directory_is_refused_by_name(checkout_with_worktree):
    main_root, worktree = checkout_with_worktree
    with pytest.raises(
        CorpusDirError, match=f"the corpus directory {main_root / 'data' / 'corpus'} does not exist"
    ):
        existing_corpus_dir({}, worktree)


def test_the_command_prints_the_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EINVOICE_CORPUS_DIR", str(tmp_path))
    assert main(["corpus-dir"]) == 0
    assert capsys.readouterr().out == f"{tmp_path.resolve()}\n"


def test_the_command_refuses_a_directory_that_is_not_there(tmp_path, monkeypatch):
    monkeypatch.setenv("EINVOICE_CORPUS_DIR", str(tmp_path / "absent"))
    with pytest.raises(SystemExit, match=r"the corpus directory .*absent does not exist"):
        main(["corpus-dir"])
