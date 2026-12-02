import csv
import json

import pytest

from labeling.__main__ import main
from labeling.allocation import allocate
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem
from labeling.strata import strata_from_scores, stratum_orders, take, write_lines, write_strata


def _items(n, prefix="k"):
    return [
        KeyedItem(key=f"{prefix}{i:03d}", representative=f"DESC {prefix}{i}", raw_count=1)
        for i in range(n)
    ]


def _scores(path, items, categories):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "row_id",
                "description",
                "preprocessed_text",
                "top_category",
                "top_confidence",
                "threshold_band_id",
                "admitted",
                "final_category",
            ]
        )
        for row_id, (item, category) in enumerate(zip(items, categories)):
            writer.writerow(
                [
                    row_id,
                    item.representative,
                    "",
                    category or "",
                    "0.5" if category else "",
                    "b",
                    "False",
                    "",
                ]
            )


def test_lines_read_back_through_the_scorer_one_record_per_representative(tmp_path):
    from training.tier1.score_corpus import read_lines

    items = [
        KeyedItem(key=f"k{i}", representative=text, raw_count=1)
        for i, text in enumerate(["ACEITE\nDE OLIVA", "ARROZ\rPREM", "AZUCAR\r", "SAL"])
    ]
    assert write_lines(tmp_path / "l.txt", items) == 4
    assert read_lines(tmp_path / "l.txt") == [item.representative for item in items]


def test_lines_refuse_a_representative_holding_a_record_separator(tmp_path):
    bad = [KeyedItem(key="x", representative="two\r\nrecords", raw_count=1)]
    with pytest.raises(ValueError, match="key 'x' has a CRLF in its representative"):
        write_lines(tmp_path / "l.txt", bad)
    assert not (tmp_path / "l.txt").exists()


def test_strata_join_by_row_and_keep_the_unscored(tmp_path):
    items = _items(3)
    _scores(tmp_path / "s.csv", items, ["alimentos", None, "bebidas"])
    assert strata_from_scores(tmp_path / "s.csv", items) == {
        "k000": "alimentos",
        "k001": None,
        "k002": "bebidas",
    }


def test_strata_refuse_a_misaligned_row(tmp_path):
    items = _items(3)
    _scores(tmp_path / "s.csv", list(reversed(items)), ["a", "b", "c"])
    with pytest.raises(
        ValueError, match="row 0 scored 'DESC k2' but the pool's row 0 is 'DESC k0'"
    ):
        strata_from_scores(tmp_path / "s.csv", items)


def test_strata_refuse_a_count_mismatch(tmp_path):
    items = _items(3)
    _scores(tmp_path / "s.csv", items[:2], ["a", "b"])
    with pytest.raises(ValueError, match="scored 2 rows for a pool of 3"):
        strata_from_scores(tmp_path / "s.csv", items)


def test_orders_skip_unscored_keys_and_take_respects_quotas():
    items = _items(6)
    groups = {i.key: n for n, i in enumerate(items)}
    strata = {"k000": "a", "k001": "a", "k002": "a", "k003": "b", "k004": None, "k005": "b"}
    orders = stratum_orders(items, groups, strata, seed=0)
    assert sorted(orders) == ["a", "b"]
    assert sum(len(v) for v in orders.values()) == 5
    allocation = allocate({"a": 1, "b": 1}, {"a": 3, "b": 2}, 3, floor=1)
    drawn = take(orders, allocation)
    assert len(drawn) == 3
    assert "k004" not in {i.key for i in drawn}


def test_orders_refuse_a_key_with_no_stratum():
    items = _items(2)
    with pytest.raises(ValueError, match="key 'k001' has no stratum"):
        stratum_orders(items, {"k000": 0, "k001": 1}, {"k000": "a"}, seed=0)


def _frame(tmp_path, n_a=60, n_b=40):
    items = _items(n_a, "a") + _items(n_b, "b")
    write_keyed(tmp_path / "pool.jsonl", items)
    with open(tmp_path / "groups.jsonl", "w", encoding="utf-8") as handle:
        for n, item in enumerate(items):
            handle.write(json.dumps({"key": item.key, "group": n // 2}) + "\n")
    write_strata(
        tmp_path / "strata.jsonl",
        {i.key: ("alimentos" if i.key.startswith("a") else "bebidas") for i in items},
    )
    composition = {
        "source": "t",
        "rows": 4,
        "taxonomy_version": "v1",
        "counts": {"alimentos": 3, "bebidas": 1},
    }
    (tmp_path / "comp.json").write_text(json.dumps(composition), encoding="utf-8")
    return items


def test_draw_cli_nests_and_withholds_by_group(tmp_path):
    _frame(tmp_path)
    write_keyed(
        tmp_path / "gold.jsonl", [KeyedItem(key="a000", representative="DESC a0", raw_count=1)]
    )
    assert (
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--composition",
                str(tmp_path / "comp.json"),
                "--sizes",
                "10,60",
                "--floor",
                "2",
                "--seed",
                "0",
                "--withhold",
                str(tmp_path / "gold.jsonl"),
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )
        == 0
    )
    small = {i.key for i in read_keyed(tmp_path / "slice-10.jsonl")}
    large = {i.key for i in read_keyed(tmp_path / "slice-60.jsonl")}
    assert small <= large and len(large) == 60
    assert "a000" not in large and "a001" not in large
    allocation = json.loads((tmp_path / "slice-allocation.json").read_text(encoding="utf-8"))
    assert (
        allocation["sizes"]["60"]["strata"]["alimentos"]["quota"]
        + allocation["sizes"]["60"]["strata"]["bebidas"]["quota"]
        == 60
    )


def test_draw_cli_proportional_to_the_frame(tmp_path):
    _frame(tmp_path, n_a=30, n_b=10)
    assert (
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--proportional",
                "--sizes",
                "8",
                "--floor",
                "0",
                "--seed",
                "0",
                "--output-prefix",
                str(tmp_path / "overlap"),
            ]
        )
        == 0
    )
    drawn = read_keyed(tmp_path / "overlap-8.jsonl")
    assert sum(1 for i in drawn if i.key.startswith("a")) == 6


def test_draw_cli_refuses_both_or_neither_mix(tmp_path):
    _frame(tmp_path)
    base = [
        "draw",
        "--pool",
        str(tmp_path / "pool.jsonl"),
        "--groups",
        str(tmp_path / "groups.jsonl"),
        "--strata",
        str(tmp_path / "strata.jsonl"),
        "--sizes",
        "8",
        "--output-prefix",
        str(tmp_path / "x"),
    ]
    with pytest.raises(SystemExit, match="exactly one of --composition or --proportional"):
        main(base)


def test_draw_cli_writes_nothing_when_a_later_size_is_refused(tmp_path):
    _frame(tmp_path)
    with pytest.raises(SystemExit, match="exceeds"):
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--composition",
                str(tmp_path / "comp.json"),
                "--sizes",
                "10,500",
                "--floor",
                "0",
                "--seed",
                "0",
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )
    assert list(tmp_path.glob("slice-*")) == []


def test_draw_cli_stratified_floor_defaults_to_ten(tmp_path):
    _frame(tmp_path)
    assert (
        main(
            [
                "draw",
                "--pool",
                str(tmp_path / "pool.jsonl"),
                "--groups",
                str(tmp_path / "groups.jsonl"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--composition",
                str(tmp_path / "comp.json"),
                "--sizes",
                "30",
                "--seed",
                "0",
                "--output-prefix",
                str(tmp_path / "slice"),
            ]
        )
        == 0
    )
    allocation = json.loads((tmp_path / "slice-allocation.json").read_text(encoding="utf-8"))
    assert allocation["floor"] == 10
    assert allocation["sizes"]["30"]["strata"]["bebidas"]["quota"] >= 10
