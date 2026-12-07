import json

import numpy
import pytest

from labeling.__main__ import main
from labeling.gold_pool import withhold_gold_pool
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem


def item(key):
    return KeyedItem(key=key, representative=key, raw_count=1)


def forty():
    items = [item(f"k{i}") for i in range(40)]
    groups = numpy.array([i % 10 for i in range(40)])
    return items, groups


def test_gold_pool_and_remaining_tail_share_no_group():
    items, groups = forty()
    original = {i.key: int(g) for i, g in zip(items, groups)}
    gold, remaining, remaining_groups = withhold_gold_pool(items, groups, size=3, seed=0)
    assert len(gold) == 3
    assert remaining
    gold_groups = {original[g.key] for g in gold}
    assert not any(original[r.key] in gold_groups for r in remaining)
    assert len(remaining_groups) == len(remaining)
    assert [original[r.key] for r in remaining] == [int(g) for g in remaining_groups]


def test_every_item_is_accounted_for_exactly_once():
    items, groups = forty()
    gold, remaining, _ = withhold_gold_pool(items, groups, size=3, seed=0)
    assert remaining
    assert {i.key for i in gold} | {i.key for i in remaining} <= {i.key for i in items}
    assert {i.key for i in gold}.isdisjoint(i.key for i in remaining)
    assert len(gold) + len(remaining) == 40 - 3 * 3


def test_size_above_group_count_still_removes_every_touched_group():
    items = [item(f"k{i}") for i in range(12)]
    groups = numpy.array([i % 3 for i in range(12)])
    original = {i.key: int(g) for i, g in zip(items, groups)}
    gold, remaining, remaining_groups = withhold_gold_pool(items, groups, size=5, seed=0)
    assert len(gold) == 5
    gold_groups = {original[g.key] for g in gold}
    assert not any(original[r.key] in gold_groups for r in remaining)
    assert len(remaining_groups) == len(remaining)
    assert remaining == []


def test_a_non_positive_size_is_refused():
    items, groups = forty()
    with pytest.raises(ValueError, match="gold pool size must be positive, got 0"):
        withhold_gold_pool(items, groups, size=0, seed=0)


def _write_groups(path, mapping):
    with open(path, "w", encoding="utf-8") as handle:
        for key, gid in mapping.items():
            handle.write(json.dumps({"key": key, "group": gid}) + "\n")


def _cli_fixture(tmp_path):
    items, groups = forty()
    tail, groups_path = tmp_path / "tail.jsonl", tmp_path / "groups.jsonl"
    write_keyed(tail, items)
    _write_groups(groups_path, {i.key: int(g) for i, g in zip(items, groups)})
    return tail, groups_path, {i.key: int(g) for i, g in zip(items, groups)}


def _run(tmp_path, tail, groups_path, size="3"):
    return main(
        [
            "gold-pool",
            "--input",
            str(tail),
            "--groups",
            str(groups_path),
            "--gold-output",
            str(tmp_path / "gold.jsonl"),
            "--tail-output",
            str(tmp_path / "rest.jsonl"),
            "--groups-output",
            str(tmp_path / "rest-groups.jsonl"),
            "--size",
            size,
            "--seed",
            "0",
        ]
    )


def test_gold_pool_verb_writes_disjoint_outputs_with_aligned_groups(tmp_path, capsys):
    tail, groups_path, original = _cli_fixture(tmp_path)
    assert _run(tmp_path, tail, groups_path) == 0
    gold = read_keyed(tmp_path / "gold.jsonl")
    rest = read_keyed(tmp_path / "rest.jsonl")
    assert len(gold) == 3
    assert rest
    assert {g.key for g in gold}.isdisjoint(r.key for r in rest)
    assert {original[g.key] for g in gold}.isdisjoint(original[r.key] for r in rest)
    rest_groups = {}
    for line in (tmp_path / "rest-groups.jsonl").read_text().splitlines():
        row = json.loads(line)
        rest_groups[row["key"]] = row["group"]
    assert rest_groups == {r.key: original[r.key] for r in rest}
    assert capsys.readouterr().out.split() == [str(len(gold)), str(len(rest))]


def test_gold_pool_verb_refuses_groups_missing_a_key(tmp_path):
    tail, groups_path, original = _cli_fixture(tmp_path)
    original.pop("k7")
    _write_groups(groups_path, original)
    with pytest.raises(SystemExit, match=r"--groups is missing 1 of 40 keys.*'k7'"):
        _run(tmp_path, tail, groups_path)


def test_gold_pool_verb_refuses_a_non_positive_size(tmp_path):
    tail, groups_path, _ = _cli_fixture(tmp_path)
    with pytest.raises(SystemExit, match="--size must be positive, got 0"):
        _run(tmp_path, tail, groups_path, size="0")
