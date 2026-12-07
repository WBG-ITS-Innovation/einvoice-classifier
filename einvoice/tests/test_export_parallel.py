from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any

import pytest

from einvoice.cascade import Attempt, ClassifyContext
from einvoice.classifiers import StubClassifier
from einvoice.cli import main
from einvoice.cli.export import build_worker_engine, complete_arguments
from einvoice.cli.parser import build_parser
from einvoice.export import run as export_run
from einvoice.export import speculation
from einvoice.export.answers import Answered, AnswerMissing
from einvoice.export.columns import row
from einvoice.export.inputs import ReadCounts, corpus_records
from einvoice.export.trace import trace
from einvoice.tests._cli_helpers import POLICY, TAXONOMY
from einvoice.tests.test_export_predictions import (
    _corpus_lines,
    _files,
    _Interrupt,
    _interrupt_on,
    _write_corpus,
)
from einvoice.tests.test_export_predictions import rules as rules
from einvoice.tiers import TierSpec, run_tiers
from einvoice.types import Item
from thresholds.schema import Thresholds

PART_ROWS = 7
CHUNK_ROWS = 3


def _flags(corpus: Path, rules: Path, out: Path, *extra: str) -> list[str]:
    return [
        "export",
        "predictions",
        "--corpus",
        str(corpus),
        "--out",
        str(out),
        "--taxonomy",
        TAXONOMY,
        "--policy",
        POLICY,
        "--intake-rules",
        str(rules),
        "--stub-tiers",
        "--tier1-confidence",
        "0.5,1.0",
        "--tier3-confidence",
        "0.3,1.0",
        "--part-rows",
        str(PART_ROWS),
        "--mode",
        "full-trace",
        *extra,
    ]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    lines = _corpus_lines()
    paired = []
    for start in range(0, len(lines), CHUNK_ROWS):
        group = lines[start : start + CHUNK_ROWS]
        paired.extend(group + group)
    return _write_corpus(tmp_path / "corpus.csv", paired + lines)


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(export_run, "CHUNK_ROWS", CHUNK_ROWS)


def _manifest(out: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    return manifest


def _body(out: Path) -> str:
    with gzip.open(out / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        handle.readline()
        return handle.read()


def _plain_cascade(corpus: Path, rules: Path, out: Path) -> str:
    args = build_parser().parse_args(_flags(corpus, rules, out))
    complete_arguments(args)
    engine = build_worker_engine(args, _manifest(out)["run_id"])
    records = list(corpus_records(corpus, ReadCounts()))
    text = io.StringIO()
    writer = export_run.csv_writer(text)
    for start in range(0, len(records), PART_ROWS):
        part = records[start : start + PART_ROWS]
        results = list(engine.classifier.classify_many([r.item for r in part]))
        for block in range(0, len(part), CHUNK_ROWS):
            for traced in trace(
                part[block : block + CHUNK_ROWS],
                results[block : block + CHUNK_ROWS],
                engine.tiers,
                engine.mode,
            ):
                writer.writerow(row(traced, engine.row_context))
    return text.getvalue()


def test_the_speculation_writes_what_the_plain_cascade_answers(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    out = tmp_path / "out"
    main(_flags(corpus, rules, out))

    assert _body(out) == _plain_cascade(corpus, rules, out)
    assert _manifest(out)["chunks"]["recomputed"] > 0


def test_the_recompute_test_needs_a_misprediction_that_changes_rows(
    tmp_path: Path, corpus: Path, rules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    monkeypatch.setattr(speculation, "_same", lambda prediction, cache: True)
    main(_flags(corpus, rules, out))

    assert _body(out) != _plain_cascade(corpus, rules, out)


def test_worker_processes_write_the_files_one_process_writes(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    main(_flags(corpus, rules, tmp_path / "one"))
    main(_flags(corpus, rules, tmp_path / "three", "--workers", "3", "--worker-threads", "1"))

    assert _files(tmp_path / "three") == _files(tmp_path / "one")
    assert _manifest(tmp_path / "one")["chunks"]["recomputed"] > 0


@pytest.mark.parametrize(("method", "call"), [("_write_part", 2), ("_write_part", 5)])
def test_a_resumed_run_recomputes_the_chunks_an_uninterrupted_one_does(
    tmp_path: Path,
    corpus: Path,
    rules: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    call: int,
) -> None:
    main(_flags(corpus, rules, tmp_path / "whole"))
    with monkeypatch.context() as patch:
        _interrupt_on(patch, method, call)
        with pytest.raises(_Interrupt):
            main(_flags(corpus, rules, tmp_path / "stopped", "--workers", "2"))
    main(_flags(corpus, rules, tmp_path / "stopped"))

    assert _files(tmp_path / "stopped") == _files(tmp_path / "whole")
    events = [
        json.loads(line)
        for line in (tmp_path / "stopped" / "run-log.jsonl").read_text().splitlines()
    ]
    assert all("recomputed_chunks" in e for e in events if e["event"] == "part")


def test_a_part_whose_simulation_diverged_is_simulated_again(
    tmp_path: Path, corpus: Path, rules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main(_flags(corpus, rules, tmp_path / "whole"))
    redone = []
    original = speculation.Speculation._redispatch

    def counted(self: speculation.Speculation, part: speculation._Part) -> None:
        redone.append(part)
        original(self, part)

    monkeypatch.setattr(speculation.Speculation, "_redispatch", counted)
    main(_flags(corpus, rules, tmp_path / "counted"))
    assert redone
    assert _files(tmp_path / "counted") == _files(tmp_path / "whole")


def test_an_answer_never_prescored_stops_the_run_rather_than_failing_one_row() -> None:
    stub = StubClassifier(
        name="t", version="t-1", taxonomy_version="v1", categories=["a"], confidence_range=(0, 1)
    )
    spec = TierSpec(name="tier1", classifier=Answered(stub, {}), threshold="tau1")

    attempt = Attempt(
        ctx=ClassifyContext(
            item=Item(invoice_id="1", line_no=1, description="x"),
            thresholds=Thresholds(tau1=0.5, tau2=0.5, tau3=0.5, band_id="b", policy_version="p"),
            normalized="x",
            taxonomy_version="v1",
        )
    )
    with pytest.raises(AnswerMissing, match="no prescored answer for 'x'"):
        run_tiers([attempt, attempt], [spec], deferred=False)
