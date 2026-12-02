import json
from pathlib import Path

import pytest

from labeling.__main__ import main
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem


def _write_singleton_groups(path: Path, items: list[KeyedItem]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for i, item in enumerate(items):
            handle.write(json.dumps({"key": item.key, "group": i}) + "\n")


def test_slices_writes_nested_files_and_a_group_disjoint_human_slice(tmp_path: Path) -> None:
    keys_path, groups_path = tmp_path / "k.jsonl", tmp_path / "g.jsonl"
    items = [KeyedItem(f"key{i}", f"key{i}", 1) for i in range(20)]
    write_keyed(keys_path, items)
    _write_singleton_groups(groups_path, items)
    prefix = str(tmp_path / "slice")
    human_out = tmp_path / "human.jsonl"
    assert (
        main(
            [
                "slices",
                "--input",
                str(keys_path),
                "--groups",
                str(groups_path),
                "--sizes",
                "5,10",
                "--seed",
                "0",
                "--output-prefix",
                prefix,
                "--human-size",
                "3",
                "--human-output",
                str(human_out),
            ]
        )
        == 0
    )
    small, large = read_keyed(f"{prefix}-5.jsonl"), read_keyed(f"{prefix}-10.jsonl")
    assert len(small) == 5 and len(large) == 10
    assert [i.key for i in small] == [i.key for i in large][:5]
    human = read_keyed(human_out)
    assert len(human) == 3
    assert {i.key for i in human}.isdisjoint(i.key for i in large)


def test_slices_refuses_non_ascending_sizes(tmp_path: Path) -> None:
    keys_path, groups_path = tmp_path / "k.jsonl", tmp_path / "g.jsonl"
    items = [KeyedItem(f"key{i}", f"key{i}", 1) for i in range(10)]
    write_keyed(keys_path, items)
    _write_singleton_groups(groups_path, items)
    with pytest.raises(SystemExit, match=r"--sizes must be strictly ascending, got '20000,5000'"):
        main(
            [
                "slices",
                "--input",
                str(keys_path),
                "--groups",
                str(groups_path),
                "--sizes",
                "20000,5000",
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )


def test_slices_refuses_a_repeated_size(tmp_path: Path) -> None:
    keys_path, groups_path = tmp_path / "k.jsonl", tmp_path / "g.jsonl"
    items = [KeyedItem(f"key{i}", f"key{i}", 1) for i in range(10)]
    write_keyed(keys_path, items)
    _write_singleton_groups(groups_path, items)
    with pytest.raises(SystemExit, match=r"--sizes must be strictly ascending, got '5,5'"):
        main(
            [
                "slices",
                "--input",
                str(keys_path),
                "--groups",
                str(groups_path),
                "--sizes",
                "5,5",
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )


def test_slices_refuses_human_size_without_human_output(tmp_path: Path) -> None:
    keys_path, groups_path = tmp_path / "k.jsonl", tmp_path / "g.jsonl"
    items = [KeyedItem(f"key{i}", f"key{i}", 1) for i in range(10)]
    write_keyed(keys_path, items)
    _write_singleton_groups(groups_path, items)
    with pytest.raises(SystemExit, match=r"--human-size 3 needs --human-output"):
        main(
            [
                "slices",
                "--input",
                str(keys_path),
                "--groups",
                str(groups_path),
                "--sizes",
                "2,4",
                "--human-size",
                "3",
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )


def test_slices_withhold_excludes_a_group_from_every_output(tmp_path: Path) -> None:
    keys_path, groups_path = tmp_path / "k.jsonl", tmp_path / "g.jsonl"
    items = [KeyedItem(f"key{i}", f"key{i}", 1) for i in range(20)]
    write_keyed(keys_path, items)
    with open(groups_path, "w", encoding="utf-8") as handle:
        for i, item in enumerate(items):
            group = 0 if item.key in ("key0", "key1") else i
            handle.write(json.dumps({"key": item.key, "group": group}) + "\n")
    withhold_path = tmp_path / "withhold.jsonl"
    write_keyed(withhold_path, [KeyedItem("key0", "key0", 1)])
    prefix = str(tmp_path / "slice")
    assert (
        main(
            [
                "slices",
                "--input",
                str(keys_path),
                "--groups",
                str(groups_path),
                "--withhold",
                str(withhold_path),
                "--sizes",
                "5",
                "--output-prefix",
                prefix,
            ]
        )
        == 0
    )
    drawn = {i.key for i in read_keyed(f"{prefix}-5.jsonl")}
    assert "key0" not in drawn and "key1" not in drawn
