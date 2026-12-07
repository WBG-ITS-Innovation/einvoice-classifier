from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from einvoice.adapters.memory import InMemoryOutputSink
from einvoice.conformance import OutputSinkContract
from einvoice.sinks import FileOutputSink, MultiSink, to_row
from einvoice.sources import FileDataSource
from einvoice.tests._cli_helpers import _write_csv
from einvoice.types import ABSTAINED, ClassificationResult, Item, ItemState, Prediction
from thresholds.schema import Thresholds


def test_source_reads_the_standard_columns(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [
            {
                "invoice_id": "INV-1",
                "line_no": "3",
                "description": "ACEITE DE OLIVA",
                "line_value": "1500.50",
                "currency": "XTS",
            }
        ],
        ["invoice_id", "line_no", "description", "line_value", "currency"],
    )

    items = list(FileDataSource(path).fetch())

    assert len(items) == 1
    assert items[0] == Item(
        invoice_id="INV-1",
        line_no=3,
        description="ACEITE DE OLIVA",
        line_value=Decimal("1500.50"),
        currency="XTS",
        context={},
        arrived_at=items[0].arrived_at,
    )


def test_source_maps_alternative_column_names(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [{"description_buyer": "CEMENTO GRIS"}],
        ["description_buyer"],
    )

    items = list(FileDataSource(path, column_map={"description": "description_buyer"}).fetch())

    assert items[0].description == "CEMENTO GRIS"


def test_source_carries_context_columns_when_present(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [{"description": "ACEITE", "seller_activity_code": "4711"}],
        ["description", "seller_activity_code"],
    )

    items = list(FileDataSource(path).fetch())

    assert items[0].context == {"seller_activity_code": "4711"}


def test_source_omits_blank_context_columns(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [{"description": "ACEITE", "seller_activity_code": ""}],
        ["description", "seller_activity_code"],
    )

    assert next(iter(FileDataSource(path).fetch())).context == {}


def test_source_tolerates_a_missing_or_unparseable_value(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [{"description": "A", "line_value": ""}, {"description": "B", "line_value": "n/a"}],
        ["description", "line_value"],
    )

    items = list(FileDataSource(path).fetch())

    assert items[0].line_value is None
    assert items[1].line_value is None


def test_source_synthesises_identifiers_when_absent(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "in.csv", [{"description": "A"}], ["description"])

    item = next(iter(FileDataSource(path).fetch()))

    assert item.invoice_id == "row-0"
    assert item.line_no == 0


def test_source_respects_limit(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "in.csv",
        [{"description": f"item {n}"} for n in range(10)],
        ["description"],
    )

    assert len(list(FileDataSource(path, limit=3).fetch())) == 3


def test_source_raises_a_clear_error_when_the_description_column_is_missing(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "in.csv", [{"other": "x"}], ["other"])

    with pytest.raises(ValueError, match="description"):
        list(FileDataSource(path).fetch())


def test_source_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_text('{"description": "ACEITE"}\n\n{"description": "CEMENTO"}\n', encoding="utf-8")

    items = list(FileDataSource(str(path)).fetch())

    assert [i.description for i in items] == ["ACEITE", "CEMENTO"]


def test_source_reads_a_csv_a_spreadsheet_exported(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_bytes("PRODUCTO\r\nACEITE\r\nCEMENTO\r\n".encode("utf-8-sig"))

    items = list(FileDataSource(str(path), column_map={"description": "PRODUCTO"}).fetch())

    assert [i.description for i in items] == ["ACEITE", "CEMENTO"]


def test_source_reads_a_jsonl_a_spreadsheet_exported(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes('{"description": "ACEITE"}\n'.encode("utf-8-sig"))

    items = list(FileDataSource(str(path)).fetch())

    assert [i.description for i in items] == ["ACEITE"]


def _result(**overrides: Any) -> ClassificationResult:
    defaults = {
        "item": Item(invoice_id="INV-1", line_no=1, description="ACEITE"),
        "state": ItemState.DONE,
        "final_category": "alimentos",
        "final_confidence": 0.9123456,
        "final_source": "tier1",
        "thresholds": Thresholds(0.7, 0.6, 0.5, "standard", "v1"),
        "taxonomy_version": "v1",
    }
    return ClassificationResult(**{**defaults, **overrides})


def test_row_carries_the_threshold_audit_columns() -> None:
    row = to_row(_result())

    assert row["threshold_band_id"] == "standard"
    assert row["threshold_policy_version"] == "v1"


def test_row_renders_missing_values_as_empty_rather_than_none() -> None:
    row = to_row(
        _result(
            state=ItemState.LOW_CONFIDENCE,
            final_category=None,
            final_confidence=None,
            final_source=None,
        )
    )

    assert row["final_category"] == ""
    assert row["final_confidence"] == ""
    assert row["final_source"] == ""


def test_the_output_records_which_model_answered() -> None:
    from einvoice.sinks import FIELDNAMES

    assert "model_versions" in FIELDNAMES

    row = to_row(
        ClassificationResult(
            item=Item(invoice_id="A", line_no=1, description="arroz"),
            state=ItemState.DONE,
            final_category="alimentos",
            final_confidence=0.9,
            final_source="tier1",
            model_versions={"tier1": "lr-ovr-64-20260830-abcd1234"},
        )
    )

    assert json.loads(row["model_versions"]) == {"tier1": "lr-ovr-64-20260830-abcd1234"}
    assert (
        to_row(
            ClassificationResult(
                item=Item(invoice_id="A", line_no=1, description="arroz"),
                state=ItemState.UNCLASSIFIABLE_NUMERIC,
                final_category=None,
                final_confidence=None,
                final_source="numeric_fallback",
            )
        )["model_versions"]
        == ""
    )


def test_the_output_records_a_tier_score_the_bar_turned_away() -> None:
    from einvoice.sinks import FIELDNAMES

    assert "tier_predictions" in FIELDNAMES

    row = to_row(
        _result(
            state=ItemState.AWAITING_TIER3,
            final_category=None,
            final_confidence=None,
            final_source=None,
            tier_predictions={
                "tier1": [
                    Prediction(category="alimentos", confidence=0.684),
                    Prediction(category="bebidas_no_alcoholicas", confidence=0.091),
                ]
            },
        )
    )

    assert row["final_confidence"] == ""
    assert json.loads(row["tier_predictions"]) == {
        "tier1": [
            {"category": "alimentos", "confidence": 0.684},
            {"category": "bebidas_no_alcoholicas", "confidence": 0.091},
        ]
    }


def test_an_abstention_is_written_as_a_tier_that_answered_nothing() -> None:
    row = to_row(
        _result(
            state=ItemState.LOW_CONFIDENCE,
            final_category=None,
            final_confidence=None,
            final_source=None,
            tier_predictions={
                "tier1": [Prediction("alimentos", 0.2)],
                "tier3": [Prediction(ABSTAINED, 0.0)],
            },
        )
    )

    assert ABSTAINED not in json.dumps(row)
    assert json.loads(row["tier_predictions"])["tier3"] == []


def test_an_unpopulated_tier_prediction_map_is_blank_rather_than_an_empty_object() -> None:
    assert to_row(_result(tier_predictions={}))["tier_predictions"] == ""


def test_sink_writes_a_header_and_one_row_per_result(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"

    receipt = FileOutputSink(str(path)).write([_result(), _result()])

    assert receipt.written == 2
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["threshold_band_id"] == "standard"


def test_the_file_sink_declares_it_needs_the_complete_result_set() -> None:
    assert FileOutputSink("unused.csv").supports_partial_results() is False


def test_rewriting_the_same_complete_set_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    results = [
        _result(),
        _result(item=Item(invoice_id="INV-2", line_no=1, description="CEMENTO")),
    ]

    FileOutputSink(str(path)).write(results)
    first = path.read_text(encoding="utf-8")
    FileOutputSink(str(path)).write(results)

    assert path.read_text(encoding="utf-8") == first
    assert len(first.splitlines()) == 3
    assert "INV-1" in first and "INV-2" in first


def test_writing_an_empty_set_truncates_what_the_sink_wrote_before(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    FileOutputSink(str(path)).write([_result()])

    assert FileOutputSink(str(path)).write([]).written == 0
    assert "INV-1" not in path.read_text(encoding="utf-8")


def test_a_second_partial_write_replaces_rather_than_appends(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    FileOutputSink(str(path)).write(
        [
            _result(),
            _result(item=Item(invoice_id="INV-2", line_no=1, description="CEMENTO")),
        ]
    )

    FileOutputSink(str(path)).write(
        [_result(item=Item(invoice_id="INV-3", line_no=1, description="ARROZ"))]
    )

    body = path.read_text(encoding="utf-8")
    assert "INV-3" in body
    assert "INV-1" not in body


def test_a_write_returns_a_receipt_naming_the_sink(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    sink = FileOutputSink(str(path))

    receipt = sink.write(
        [_result(), _result(item=Item(invoice_id="INV-1", line_no=2, description="ACEITE"))]
    )

    assert receipt.written == 2
    assert receipt.sink == f"file:{path}"
    assert receipt.parts == ()


def test_a_crash_mid_write_leaves_the_previous_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    FileOutputSink(str(path)).write([_result()])
    before = path.read_text(encoding="utf-8")

    def explode(_: object) -> None:
        raise RuntimeError("sink died mid-write")

    sink = FileOutputSink(str(path))
    with mock.patch("einvoice.sinks.to_row", side_effect=explode), pytest.raises(RuntimeError):
        sink.write([_result(item=Item(invoice_id="INV-2", line_no=1, description="CEMENTO"))])

    assert path.read_text(encoding="utf-8") == before
    assert list(path.parent.glob("*.tmp*")) == []


def test_a_failed_rename_leaves_no_temp_file_and_the_previous_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    FileOutputSink(str(path)).write([_result()])
    before = path.read_text(encoding="utf-8")

    sink = FileOutputSink(str(path))
    with (
        mock.patch("einvoice.sinks.os.replace", side_effect=OSError("rename failed")),
        pytest.raises(OSError),
    ):
        sink.write([_result(item=Item(invoice_id="INV-2", line_no=1, description="CEMENTO"))])

    assert path.read_text(encoding="utf-8") == before
    assert list(path.parent.glob("*.tmp*")) == []


class TestFileOutputSink(OutputSinkContract):
    @pytest.fixture(autouse=True)
    def _path(self, tmp_path: Path) -> None:
        self._file = tmp_path / "out.csv"

    def make_sink(self) -> Any:
        sink = FileOutputSink(str(self._file))

        def read_back() -> dict[tuple[str, int], str]:
            if not self._file.exists():
                return {}
            with open(self._file, newline="", encoding="utf-8") as handle:
                return {
                    (row["invoice_id"], int(row["line_no"])): row["final_category"]
                    for row in csv.DictReader(handle)
                }

        return sink, read_back


def test_a_fan_out_delivers_to_every_child() -> None:
    a, b = InMemoryOutputSink(), InMemoryOutputSink()
    receipt = MultiSink((a, b)).write([_result()])
    assert set(a.rows) == set(b.rows) == {("INV-1", 1)}
    assert receipt.written == 1
    assert [part.sink for part in receipt.parts] == ["memory", "memory"]


def test_one_child_failing_fails_the_whole_write() -> None:
    class Broken:
        def write(self, results: object) -> None:
            raise RuntimeError("child sink is down")

        def supports_partial_results(self) -> bool:
            return True

    good = InMemoryOutputSink()
    with pytest.raises(RuntimeError):
        MultiSink((good, Broken())).write([_result()])


def test_a_fan_out_needs_the_results_more_than_once() -> None:
    a, b = InMemoryOutputSink(), InMemoryOutputSink()
    MultiSink((a, b)).write(result for result in [_result()])
    assert set(a.rows) == set(b.rows) == {("INV-1", 1)}


def test_a_fan_out_supports_partial_results_only_if_every_child_does() -> None:
    partial = InMemoryOutputSink()
    replacing = FileOutputSink("/tmp/unused.csv")
    assert MultiSink((partial,)).supports_partial_results() is True
    assert MultiSink((partial, replacing)).supports_partial_results() is False


class TestMultiSink(OutputSinkContract):
    def make_sink(self) -> Any:
        a, b = InMemoryOutputSink(), InMemoryOutputSink()
        return MultiSink((a, b)), lambda: {k: v["final_category"] for k, v in a.rows.items()}
