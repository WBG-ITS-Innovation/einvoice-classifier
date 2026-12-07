import pytest

from labeling.io import read_keyed, read_routed, write_keyed, write_routed
from labeling.keys import KeyedItem
from labeling.routing import Outcome, Routed


def test_keyed_items_round_trip(tmp_path):
    path = tmp_path / "keys.jsonl"
    items = [
        KeyedItem(key="arroz", representative="ARROZ PREM 10LB", raw_count=42),
        KeyedItem(key="", representative="v001603", raw_count=7),
    ]
    write_keyed(path, items)
    assert read_keyed(path) == items


def test_routed_rows_round_trip(tmp_path):
    path = tmp_path / "routed.jsonl"
    rows = [
        (KeyedItem("arroz", "ARROZ", 1), Routed(Outcome.PASS_THROUGH)),
        (
            KeyedItem("descuento", "DESCUENTO", 2),
            Routed(Outcome.OUT_OF_SCOPE, rule="early-payment-discount"),
        ),
    ]
    write_routed(path, rows)
    assert read_routed(path) == rows


def test_a_truncated_line_is_refused_rather_than_skipped(tmp_path):
    path = tmp_path / "keys.jsonl"
    path.write_text('{"key": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_keyed(path)


def test_reading_an_empty_file_gives_no_rows(tmp_path):
    path = tmp_path / "keys.jsonl"
    path.write_text("", encoding="utf-8")
    assert read_keyed(path) == []


def test_a_generator_that_raises_after_two_rows_leaves_no_file_for_write_keyed(tmp_path):
    path = tmp_path / "keys.jsonl"

    def rows():
        yield KeyedItem("a", "A", 1)
        yield KeyedItem("b", "B", 1)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_keyed(path, rows())
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_a_generator_that_raises_after_one_row_leaves_no_file_for_write_routed(tmp_path):
    path = tmp_path / "routed.jsonl"

    def rows():
        yield (KeyedItem("a", "A", 1), Routed(Outcome.PASS_THROUGH))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_routed(path, rows())
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_read_keyed_refuses_a_routed_file(tmp_path):
    path = tmp_path / "routed.jsonl"
    write_routed(
        path,
        [
            (
                KeyedItem("descuento", "DESCUENTO", 1),
                Routed(Outcome.OUT_OF_SCOPE, rule="early-payment-discount"),
            )
        ],
    )
    with pytest.raises(ValueError, match="routed file rather than a keyed one"):
        read_keyed(path)


def test_a_truncated_json_line_names_its_own_row(tmp_path):
    path = tmp_path / "keys.jsonl"
    path.write_text(
        '{"key": "a", "representative": "A", "raw_count": 1}\n'
        '{"key": "b", "representative": "B", "raw_count": 1}\n'
        '{"key": "c"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"line 3: not valid JSON"):
        read_keyed(path)


def test_a_routed_row_carries_its_reason_through_a_round_trip(tmp_path):
    path = tmp_path / "routed.jsonl"
    rows = [
        (
            KeyedItem("sdrtr", "SDRTR1", 3),
            Routed(
                Outcome.OUT_OF_SCOPE, None, "intake-reservation-sdrtr", "insufficient_information"
            ),
        ),
        (KeyedItem("arroz", "ARROZ", 1), Routed(Outcome.PASS_THROUGH)),
    ]
    write_routed(path, rows)
    assert read_routed(path) == rows


def test_a_routed_row_written_before_reasons_reads_with_reason_none(tmp_path):
    path = tmp_path / "routed.jsonl"
    path.write_text(
        '{"key": "k", "representative": "K", "raw_count": 2, "outcome": "out_of_scope",'
        ' "category": null, "rule": "credit-note"}\n'
    )
    ((_item, routed),) = read_routed(path)
    assert (routed.rule, routed.reason) == ("credit-note", None)
