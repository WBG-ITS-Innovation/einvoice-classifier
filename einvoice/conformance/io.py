from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from einvoice.conformance._fixtures import _item, _result
from einvoice.types import ClassificationResult


class OutputSinkContract:
    def make_sink(self) -> Any:
        raise NotImplementedError

    def test_write_returns_a_receipt_counting_what_it_accepted(self) -> None:
        sink, _ = self.make_sink()
        receipt = sink.write([_result(_item("INV-1")), _result(_item("INV-2"))])
        assert receipt.written == 2
        assert receipt.sink

    def test_redelivering_the_same_results_leaves_one_record_each(self) -> None:
        sink, read_back = self.make_sink()
        batch = [_result(_item("INV-1")), _result(_item("INV-2"))]
        sink.write(batch)
        sink.write(batch)
        assert len(read_back()) == 2

    def test_a_partial_sink_accumulates_across_calls(self) -> None:
        sink, read_back = self.make_sink()
        if not sink.supports_partial_results():
            pytest.skip("sink replaces its contents on every call")
        sink.write([_result(_item("INV-1"))])
        sink.write([_result(_item("INV-2"))])
        assert len(read_back()) == 2

    def test_a_non_partial_sink_replaces_its_contents(self) -> None:
        sink, read_back = self.make_sink()
        if sink.supports_partial_results():
            pytest.skip("sink accumulates across calls")
        sink.write([_result(_item("INV-1"))])
        sink.write([_result(_item("INV-2"))])
        assert len(read_back()) == 1

    def test_a_redelivered_result_updates_its_own_record(self) -> None:
        sink, read_back = self.make_sink()
        if not sink.supports_partial_results():
            pytest.skip("sink replaces its contents on every call")
        sink.write([_result(_item("INV-1"), category="alimentos")])
        sink.write([_result(_item("INV-1"), category="bebidas")])
        content = read_back()
        assert len(content) == 1
        assert content[("INV-1", 1)] == "bebidas"

    def test_a_failed_write_leaves_previously_published_content_unchanged(self) -> None:
        sink, read_back = self.make_sink()
        sink.write([_result(_item("INV-1"), category="alimentos")])
        before = read_back()

        def _raises_partway() -> Iterator[ClassificationResult]:
            yield _result(_item("INV-2"), category="bebidas")
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            sink.write(_raises_partway())

        assert read_back() == before

    def test_the_answer_is_a_property_of_the_sink_not_a_call(self) -> None:
        sink, _ = self.make_sink()
        answer = sink.supports_partial_results()
        sink.write([_result(_item("INV-1"))])
        assert sink.supports_partial_results() is answer
