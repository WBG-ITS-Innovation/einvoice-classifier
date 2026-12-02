import json
import re

import pytest

from labeling.__main__ import main
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem


def _frame(tmp_path, group_sizes, missing=()):
    items, rows = [], []
    for g, n in enumerate(group_sizes):
        for m in range(n):
            key = f"g{g:03d}m{m:03d}"
            items.append(KeyedItem(key=key, representative=f"DESC {key}", raw_count=1))
            if key not in missing:
                rows.append({"key": key, "group": g})
    write_keyed(tmp_path / "pool.jsonl", items)
    (tmp_path / "groups.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return items


def _draw(tmp_path, *extra, prefix="set"):
    return main(
        [
            "draw",
            "--uniform",
            "--pool",
            str(tmp_path / "pool.jsonl"),
            "--groups",
            str(tmp_path / "groups.jsonl"),
            "--output-prefix",
            str(tmp_path / prefix),
            *extra,
        ]
    )


def _keys(path):
    return [item.key for item in read_keyed(path)]


def _group(key):
    return key.split("m")[0]


def _report(tmp_path, prefix="set"):
    return json.loads((tmp_path / f"{prefix}-draw.json").read_text(encoding="utf-8"))


def test_a_large_group_gives_one_key_like_any_other(tmp_path):
    _frame(tmp_path, [50] + [1] * 50)
    assert _draw(tmp_path, "--sizes", "51", "--seed", "0") == 0
    keys = _keys(tmp_path / "set-51.jsonl")
    assert len(keys) == 51
    assert sum(1 for k in keys if _group(k) == "g000") == 1
    assert _report(tmp_path)["sizes"]["51"] == {"keys": 51, "groups": 51}


def test_sizes_nest(tmp_path):
    _frame(tmp_path, [2] * 40)
    assert _draw(tmp_path, "--sizes", "10,30", "--seed", "0") == 0
    small, large = _keys(tmp_path / "set-10.jsonl"), _keys(tmp_path / "set-30.jsonl")
    assert len(small) == 10 and len(large) == 30
    assert set(small) <= set(large)


def test_every_group_a_withheld_key_belongs_to_is_withheld(tmp_path):
    _frame(tmp_path, [2] * 40)
    write_keyed(
        tmp_path / "gold.jsonl",
        [KeyedItem(key="g000m000", representative="DESC g000m000", raw_count=1)],
    )
    assert (
        _draw(tmp_path, "--sizes", "39", "--seed", "0", "--withhold", str(tmp_path / "gold.jsonl"))
        == 0
    )
    keys = _keys(tmp_path / "set-39.jsonl")
    assert not any(_group(k) == "g000" for k in keys)
    report = _report(tmp_path)
    assert (
        report["pool_keys"],
        report["withheld_keys"],
        report["available_keys"],
        report["available_groups"],
    ) == (80, 1, 78, 39)


def test_a_size_past_the_groups_takes_a_second_key_and_says_so(tmp_path):
    _frame(tmp_path, [2] * 10)
    assert _draw(tmp_path, "--sizes", "15", "--seed", "0") == 0
    assert _report(tmp_path)["sizes"]["15"] == {"keys": 15, "groups": 10}


def test_a_seed_reproduces_a_draw_and_another_seed_moves_it(tmp_path):
    _frame(tmp_path, [1] * 100)
    for prefix, seed in (("a", "3"), ("b", "3"), ("c", "4")):
        assert _draw(tmp_path, "--sizes", "10", "--seed", seed, prefix=prefix) == 0
    assert (tmp_path / "a-10.jsonl").read_bytes() == (tmp_path / "b-10.jsonl").read_bytes()
    assert set(_keys(tmp_path / "a-10.jsonl")) != set(_keys(tmp_path / "c-10.jsonl"))


def test_nothing_is_written_when_a_later_size_is_refused(tmp_path):
    _frame(tmp_path, [2] * 10)
    with pytest.raises(
        SystemExit, match="size 500 exceeds the 20 keys available after withholding"
    ):
        _draw(tmp_path, "--sizes", "10,500", "--seed", "0")
    assert list(tmp_path.glob("set-*")) == []


def test_a_pool_key_with_no_group_is_refused(tmp_path):
    _frame(tmp_path, [2] * 10, missing=("g003m001",))
    with pytest.raises(SystemExit, match="1 keys have no group, first 'g003m001'"):
        _draw(tmp_path, "--sizes", "5", "--seed", "0")
    assert list(tmp_path.glob("set-*")) == []


@pytest.mark.parametrize(
    "extra, flag",
    [
        (["--strata", "s.jsonl"], "--strata"),
        (["--composition", "c.json"], "--composition"),
        (["--proportional"], "--proportional"),
        (["--floor", "0"], "--floor"),
    ],
)
def test_uniform_refuses_each_stratified_flag_by_name(tmp_path, extra, flag):
    _frame(tmp_path, [1] * 10)
    with pytest.raises(SystemExit, match=re.escape(f"--uniform draws without strata; drop {flag}")):
        _draw(tmp_path, "--sizes", "5", *extra)


def test_a_stratified_draw_without_strata_is_refused(tmp_path):
    _frame(tmp_path, [1] * 10)
    with pytest.raises(SystemExit, match="a stratified draw needs --strata"):
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--proportional",
                "--sizes",
                "5",
                "--output-prefix",
                str(tmp_path / "set"),
            ]
        )


def test_a_size_of_zero_is_refused_and_nothing_written(tmp_path):
    _frame(tmp_path, [1] * 10)
    with pytest.raises(SystemExit, match=re.escape("every size must be positive, got '0,5'")):
        _draw(tmp_path, "--sizes", "0,5", "--seed", "0")
    assert list(tmp_path.glob("set-*")) == []


@pytest.mark.parametrize("sizes", ["5,5", "5,3"])
def test_sizes_that_do_not_ascend_are_refused_and_nothing_written(tmp_path, sizes):
    _frame(tmp_path, [1] * 10)
    with pytest.raises(
        SystemExit, match=re.escape(f"--sizes must be strictly ascending, got '{sizes}'")
    ):
        _draw(tmp_path, "--sizes", sizes, "--seed", "0")
    assert list(tmp_path.glob("set-*")) == []


def _similar_frame(tmp_path):
    import numpy

    from labeling.encode import write_vectors

    items = _frame(tmp_path, [1] * 6)
    rows = numpy.asarray(
        [[1, 0, 0], [1, 0.05, 0], [0.8, 0.6, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]],
        dtype=numpy.float32,
    )
    rows /= numpy.linalg.norm(rows, axis=1, keepdims=True)
    write_vectors(tmp_path / "vectors.npz", [i.key for i in items], rows, "cpu")
    write_keyed(tmp_path / "gold.jsonl", [items[0]])
    return ["--withhold", str(tmp_path / "gold.jsonl"), "--vectors", str(tmp_path / "vectors.npz")]


def test_withhold_similar_removes_a_near_copy_of_a_withheld_key_in_another_group(tmp_path):
    extra = _similar_frame(tmp_path)
    assert _draw(tmp_path, "--sizes", "4", "--seed", "0", "--withhold-similar", "0.9", *extra) == 0
    keys = set(_keys(tmp_path / "set-4.jsonl"))
    assert keys == {"g002m000", "g003m000", "g004m000", "g005m000"}
    report = _report(tmp_path)
    assert (
        report["similar_threshold"],
        report["similar_excluded_keys"],
        report["available_keys"],
    ) == (0.9, 1, 4)


def test_withhold_similar_refuses_a_size_the_exclusion_leaves_no_room_for(tmp_path):
    extra = _similar_frame(tmp_path)
    with pytest.raises(SystemExit, match="size 5 exceeds the 4 keys available after withholding"):
        _draw(tmp_path, "--sizes", "5", "--seed", "0", "--withhold-similar", "0.9", *extra)


def test_withhold_similar_refuses_a_key_with_no_vector(tmp_path):
    import numpy

    from labeling.encode import write_vectors

    extra = _similar_frame(tmp_path)
    write_vectors(
        tmp_path / "vectors.npz",
        ["g000m000"],
        numpy.asarray([[1, 0, 0]], dtype=numpy.float32),
        "cpu",
    )
    with pytest.raises(SystemExit, match="5 keys have no vector in --vectors, first 'g001m000'"):
        _draw(tmp_path, "--sizes", "2", "--seed", "0", "--withhold-similar", "0.9", *extra)
    assert list(tmp_path.glob("set-*")) == []


@pytest.mark.parametrize(
    "args, message",
    [
        (["--withhold-similar", "0.9"], "--withhold-similar needs --vectors"),
        (
            ["--withhold-similar", "0.9", "--vectors", "v.npz"],
            "--withhold-similar needs --withhold",
        ),
        (
            ["--withhold-similar", "1.5", "--vectors", "v.npz", "--withhold", "g.jsonl"],
            "--withhold-similar must be a cosine similarity in (0, 1], got 1.5",
        ),
        (["--vectors", "v.npz"], "--vectors is read only with --withhold-similar"),
    ],
)
def test_withhold_similar_flags_are_refused_by_name(tmp_path, args, message):
    _frame(tmp_path, [1] * 6)
    with pytest.raises(SystemExit, match=re.escape(message)):
        _draw(tmp_path, "--sizes", "2", *args)


def test_withhold_similar_applies_only_to_a_uniform_draw(tmp_path):
    _frame(tmp_path, [1] * 6)
    with pytest.raises(SystemExit, match=re.escape("--withhold-similar applies only to --uniform")):
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--strata",
                "s.jsonl",
                "--proportional",
                "--sizes",
                "2",
                "--withhold-similar",
                "0.9",
                "--vectors",
                "v.npz",
                "--withhold",
                "g.jsonl",
                "--output-prefix",
                str(tmp_path / "set"),
            ]
        )
