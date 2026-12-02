from __future__ import annotations

import csv
import gzip
import io
import json
import os
import runpy
import subprocess
from pathlib import Path

import pytest

from einvoice.cli import main
from einvoice.conformance import CacheContract
from einvoice.export import run as export_run
from einvoice.export.journal import JournaledCache
from einvoice.normalize import DEFAULT_NORMALIZATION, normalize
from einvoice.ports import CacheFilter
from einvoice.tests._cli_helpers import POLICY, TAXONOMY

ROOT = Path(__file__).resolve().parents[2]

BASES = [
    "ACEITE DE OLIVA EXTRA VIRGEN 1LT",
    "CEMENTO GRIS TIPO I 42.5KG",
    "SERVICIO DE MANTENIMIENTO PREVENTIVO",
    "GALLETAS DE AVENA PAQ 12",
    "TORNILLO GALVANIZADO 1/4",
    "PAPEL BOND CARTA RESMA",
    "Persona Inventada Ejemplo",
    "Comision Afiliados 000001234567890 Fecha:2026/03/11",
    "98765",
]

AWKWARD = [
    'TUBO PVC "SCH40", 1/2 PULG',
    "linea partida\ncon salto",
    "  espacios alrededor  ",
    "NA",
    "Ñame con tilde: café",
]

RULES = """\
version: t1
taxonomy_version: v1
patterns:
  - name: comision
    match: '^comision\\b'
    category: servicios_financieros_y_de_seguros
  - name: trn_ach
    match: '^trn.?ach\\b'
    category: servicios_financieros_y_de_seguros
  - name: invented-person
    match: '^persona\\s+inventada'
    out_of_scope: not_goods_or_services
"""


def _variants(text: str, index: int) -> str:
    return [text, text.lower(), f"  {text}", text.replace(" ", "  ")][index % 4]


def _corpus_lines() -> list[str]:
    lines = [_variants(BASES[i % len(BASES)], i // len(BASES)) for i in range(36)]
    lines[5:5] = AWKWARD
    lines.insert(12, "")
    return lines


def _write_corpus(path: Path, lines: list[str]) -> Path:
    path.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(lines).encode("utf-8"))
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return _write_corpus(tmp_path / "corpus.csv", _corpus_lines())


@pytest.fixture
def rules(tmp_path: Path) -> Path:
    path = tmp_path / "rules.yaml"
    path.write_text(RULES, encoding="utf-8")
    return path


def _export(out: Path, source: list[str], rules: Path, *extra: str) -> int:
    return main(
        [
            "export",
            "predictions",
            *source,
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
            "7",
            *extra,
        ]
    )


def _rows(out: Path, name: str = "predictions") -> list[dict[str, str]]:
    with gzip.open(out / f"{name}.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _files(out: Path) -> dict[str, bytes]:
    return {
        name: (out / name).read_bytes()
        for name in ("predictions.csv.gz", "manifest.json", "CODEBOOK.md")
    }


DECISION = (
    "line_id",
    "final_category",
    "final_confidence",
    "decided_by",
    "status",
    "cache_hit",
    "cache_written_by",
)


def test_every_input_line_becomes_one_row_with_every_column(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)

    rows = _rows(tmp_path / "out")
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())

    assert len(rows) == len(_corpus_lines()) - 1
    assert manifest["rows"] == len(rows)
    assert manifest["input"] == {"read": len(_corpus_lines()), "sampled_out": 0, "blank_skipped": 1}
    assert list(rows[0]) == [c["name"] for c in manifest["columns"]]
    assert [int(r["line_id"]) for r in rows] == [
        n for n, line in enumerate(_corpus_lines(), start=1) if line.strip()
    ]


def test_awkward_text_survives_the_round_trip_exactly(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)

    by_text = {r["description"]: r for r in _rows(tmp_path / "out")}

    for text in AWKWARD:
        assert text in by_text
        assert by_text[text]["description_normalized"] == normalize(text, DEFAULT_NORMALIZATION)
    raw = gzip.decompress((tmp_path / "out" / "predictions.csv.gz").read_bytes()).decode("utf-8")
    assert '"NA"' in raw
    assert not raw.startswith("﻿")
    assert "\r" not in raw


def test_a_missing_value_is_an_empty_unquoted_field_and_text_is_always_quoted(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)
    raw = gzip.decompress((tmp_path / "out" / "predictions.csv.gz").read_bytes()).decode("utf-8")
    numeric = next(line for line in raw.splitlines() if ',"98765","98765",' in line)
    assert ",," in numeric
    assert '""' not in numeric.replace('"98765"', "")


def test_an_intake_rule_and_a_numeric_line_leave_every_tier_column_empty(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus), "--mode", "full-trace"], rules)
    rows = {r["description"]: r for r in _rows(tmp_path / "out")}

    person = rows["Persona Inventada Ejemplo"]
    commission = rows["Comision Afiliados 000001234567890 Fecha:2026/03/11"]
    numeric = rows["98765"]

    assert (person["intake_outcome"], person["status"]) == ("out_of_scope", "out_of_scope")
    assert person["out_of_scope_reason"] == "not_goods_or_services"
    assert (commission["intake_outcome"], commission["decided_by"]) == ("category", "intake_rule")
    assert commission["final_confidence"] == "1.0"
    assert (numeric["numeric_only"], numeric["status"]) == ("TRUE", "numeric_only")
    for row in (person, commission, numeric):
        assert row["cache_hit"] == ""
        assert all(row[k] == "" for k in row if k.startswith(("tier1_", "tier3_"))), row


def test_a_cache_hit_names_the_tier_whose_answer_it_reused(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)
    rows = _rows(tmp_path / "out")

    hits = [r for r in rows if r["cache_hit"] == "TRUE"]
    assert hits
    for hit in hits:
        assert hit["decided_by"] == "cache"
        writer = next(
            r
            for r in rows
            if r["description_normalized"] == hit["description_normalized"]
            and r["decided_by"] in ("tier1", "tier3")
        )
        assert hit["cache_written_by"] == writer["decided_by"]
        assert hit["final_category"] == writer["final_category"]


def test_the_full_trace_adds_answers_and_changes_no_decision(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "decided", ["--corpus", str(corpus)], rules)
    _export(tmp_path / "trace", ["--corpus", str(corpus), "--mode", "full-trace"], rules)

    decided, traced = _rows(tmp_path / "decided"), _rows(tmp_path / "trace")

    assert [[r[k] for k in DECISION] for r in decided] == [[r[k] for k in DECISION] for r in traced]
    assert {r["tier3_scored"] for r in decided} <= {"cascade", ""}
    shadowed = [r for r in traced if r["tier3_scored"] == "trace"]
    assert shadowed
    for row in shadowed:
        assert row["decided_by"] in ("tier1", "cache")
        assert row["tier3_category"] and row["tier3_decided"] == "FALSE"
    for row in traced:
        if row["decided_by"] == "cache":
            assert row["tier1_scored"] == "trace"


def test_a_tier_is_cleared_exactly_when_its_confidence_meets_its_threshold(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus), "--mode", "full-trace"], rules)

    scored = [r for r in _rows(tmp_path / "out") if r["tier1_scored"]]
    assert {r["tier1_cleared"] for r in scored} == {"TRUE", "FALSE"}
    for row in scored:
        cleared = float(row["tier1_confidence"]) >= float(row["tier1_threshold"])
        assert row["tier1_cleared"] == ("TRUE" if cleared else "FALSE")
        if row["decided_by"] == "tier1":
            assert row["tier1_cleared"] == "TRUE"


def test_two_runs_of_one_command_write_identical_files(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    for out in ("first", "second"):
        _export(tmp_path / out, ["--corpus", str(corpus), "--mode", "full-trace"], rules)

    first, second = _files(tmp_path / "first"), _files(tmp_path / "second")
    assert first["predictions.csv.gz"] == second["predictions.csv.gz"]
    assert json.loads(first["manifest.json"])["parameters"]["input"] != {}


class _Interrupt(BaseException): ...


def _interrupt_on(monkeypatch: pytest.MonkeyPatch, method: str, call: int) -> None:
    original = getattr(export_run.Export, method)
    calls = {"n": 0}

    def interrupted(self: export_run.Export, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == call:
            raise _Interrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(export_run.Export, method, interrupted)


@pytest.mark.parametrize(
    ("method", "call"),
    [("_write_part", 2), ("_write_part", 4), ("_checkpoint", 3), ("_assemble", 1)],
)
def test_a_run_stopped_anywhere_resumes_to_the_same_files(
    tmp_path: Path,
    corpus: Path,
    rules: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    call: int,
) -> None:
    source = ["--corpus", str(corpus), "--mode", "full-trace"]
    _export(tmp_path / "whole", source, rules)

    with monkeypatch.context() as patch:
        _interrupt_on(patch, method, call)
        with pytest.raises(_Interrupt):
            _export(tmp_path / "stopped", source, rules)
    assert not (tmp_path / "stopped" / "manifest.json").exists()
    assert (tmp_path / "stopped" / "checkpoint.json").exists()

    _export(tmp_path / "stopped", source, rules)

    assert _files(tmp_path / "stopped") == _files(tmp_path / "whole")
    assert not (tmp_path / "stopped" / "parts").exists()
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "stopped" / "run-log.jsonl").read_text().splitlines()
    ]
    assert events.count("start") == 2 and events[-1] == "finished"


def test_the_resume_test_needs_a_cache_hit_across_a_part_boundary(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)
    rows = _rows(tmp_path / "out")
    part_of = {int(r["line_id"]): i // 7 for i, r in enumerate(rows)}
    first_writer: dict[str, int] = {}
    for r in rows:
        if r["decided_by"] in ("tier1", "tier3"):
            first_writer.setdefault(r["description_normalized"], part_of[int(r["line_id"])])
    assert any(
        part_of[int(r["line_id"])] > first_writer[r["description_normalized"]]
        for r in rows
        if r["cache_hit"] == "TRUE"
    )


def test_a_resume_with_different_settings_is_refused(
    tmp_path: Path, corpus: Path, rules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ["--corpus", str(corpus)]
    with monkeypatch.context() as patch:
        _interrupt_on(patch, "_write_part", 2)
        with pytest.raises(_Interrupt):
            _export(tmp_path / "out", source, rules)

    with pytest.raises(SystemExit, match=r"different settings \(mode\)"):
        _export(tmp_path / "out", [*source, "--mode", "full-trace"], rules)


def test_a_finished_export_is_never_overwritten(tmp_path: Path, corpus: Path, rules: Path) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)

    with pytest.raises(SystemExit, match="already holds a finished export"):
        _export(tmp_path / "out", ["--corpus", str(corpus)], rules)


def test_a_damaged_part_stops_the_resume(
    tmp_path: Path, corpus: Path, rules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ["--corpus", str(corpus)]
    with monkeypatch.context() as patch:
        _interrupt_on(patch, "_write_part", 3)
        with pytest.raises(_Interrupt):
            _export(tmp_path / "out", source, rules)
    (tmp_path / "out" / "parts" / "part-00001.csv.gz").write_bytes(b"damaged")

    with pytest.raises(SystemExit, match="does not match its checkpoint"):
        _export(tmp_path / "out", source, rules)


def test_a_live_run_holds_its_directory(tmp_path: Path, corpus: Path, rules: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / export_run.LOCK).write_text(f"{os.getpid()}\n")

    with pytest.raises(SystemExit, match="is already exporting"):
        _export(out, ["--corpus", str(corpus)], rules)


def test_a_sample_keeps_the_records_the_replay_pilot_drew(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    script = ROOT / "experiments" / "replay-pilot" / "to_landing.py"
    if not script.exists():
        pytest.skip("the replay pilot's script is not in this tree")
    landing = tmp_path / "landing"
    module = runpy.run_path(str(script))
    module["main"](
        ["--corpus", str(corpus), "--out-dir", str(landing), "--fraction", "0.4", "--seed", "7"]
    )
    drawn = [
        int(json.loads(line)["invoice_id"].removeprefix("replay-"))
        for part in sorted(landing.glob("part-*.jsonl"))
        for line in part.read_text().splitlines()
    ]

    _export(
        tmp_path / "out",
        ["--corpus", str(corpus), "--sample-fraction", "0.4", "--sample-seed", "7"],
        rules,
    )

    assert drawn
    assert [int(r["line_id"]) for r in _rows(tmp_path / "out")] == drawn


def test_the_gold_set_carries_its_labels_and_halves(tmp_path: Path, rules: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in [
                {"key": "a", "description": "CEMENTO GRIS", "category": "material_mineral"},
                {
                    "key": "b",
                    "description": "Persona Inventada",
                    "category": None,
                    "reason": "not_goods_or_services",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"side": {"a": "tune", "b": "test"}}))

    _export(tmp_path / "out", ["--gold", str(gold), "--gold-split", str(split)], rules)
    rows = _rows(tmp_path / "out")

    assert [(r["gold_category"], r["gold_out_of_scope_reason"], r["gold_half"]) for r in rows] == [
        ("material_mineral", "", "tune"),
        ("", "not_goods_or_services", "test"),
    ]
    assert rows[0]["gold_category_name"] == "Material mineral"


def test_the_codebook_documents_every_column_and_reads_them_with_their_types(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    codebook = (tmp_path / "out" / "CODEBOOK.md").read_text()

    for column in manifest["columns"]:
        assert f"| {column['name']} | {column['type']} |" in codebook
    codes = "".join(
        {"integer": "i", "double": "d", "character": "c", "logical": "l"}[c["type"]]
        for c in manifest["columns"]
    )
    assert f'col_types = "{codes}"' in codebook
    assert manifest["files"]["CODEBOOK.md"]["sha256"]
    assert manifest["run_id"] in codebook


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--gold-split", "x.json"], "pass it with --gold"),
        (["--sample-fraction", "0.5"], "go together"),
    ],
)
def test_a_contradictory_request_is_refused(
    tmp_path: Path, corpus: Path, rules: Path, extra: list[str], message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        _export(tmp_path / "out", ["--corpus", str(corpus), *extra], rules)


def test_a_sample_of_the_gold_set_is_refused(tmp_path: Path, rules: Path) -> None:
    with pytest.raises(SystemExit, match="exported whole"):
        _export(
            tmp_path / "out",
            ["--gold", "g.jsonl", "--sample-fraction", "0.5", "--sample-seed", "1"],
            rules,
        )


def test_a_delivery_without_models_is_refused(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EINVOICE_TIER1_MODEL", raising=False)
    with pytest.raises(SystemExit, match="no tier-1 model"):
        main(["export", "predictions", "--corpus", str(corpus), "--out", str(tmp_path / "o")])


def test_an_export_into_a_tracked_directory_is_refused(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    with pytest.raises(SystemExit, match="inside a git working tree and not ignored"):
        _export(ROOT / "docs" / "never-written", ["--corpus", str(corpus)], rules)
    assert not (ROOT / "docs" / "never-written").exists()


def test_a_kill_mid_write_leaves_nothing_a_resume_keeps(
    tmp_path: Path, corpus: Path, rules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ["--corpus", str(corpus)]
    _export(tmp_path / "whole", source, rules)
    with monkeypatch.context() as patch:
        _interrupt_on(patch, "_write_part", 3)
        with pytest.raises(_Interrupt):
            _export(tmp_path / "stopped", source, rules)
    stopped = tmp_path / "stopped"
    (stopped / ".checkpoint.json.tmp").write_text("{half")
    (stopped / ".predictions.csv.gz.tmp").write_bytes(b"\x1f\x8b")
    (stopped / "parts" / ".part-00003.csv.gz.tmp").write_bytes(b"\x1f\x8b")
    (stopped / "parts" / "part-00003.csv.gz").write_bytes(b"written, never checkpointed")

    _export(stopped, source, rules)

    assert _files(stopped) == _files(tmp_path / "whole")
    assert not list(stopped.rglob("*.tmp"))


class TestJournaledCache(CacheContract):
    def make_cache(self) -> JournaledCache:
        return JournaledCache()


def test_a_replayed_journal_rebuilds_the_same_entries() -> None:
    from einvoice.conformance.cache import _cached

    cache = JournaledCache()
    cache.put("aceite", _cached("alimentos"), normalization="n")
    cache.put("cemento", _cached("material_mineral", source_tier="tier3"), normalization="n")
    cache.put("aceite", _cached("bebidas"), normalization="n")
    cache.invalidate(CacheFilter(source_tier="tier3"))
    journal = cache.drain()

    rebuilt = JournaledCache()
    rebuilt.replay(io.StringIO("\n".join(journal)))

    assert len(rebuilt) == len(cache) == 1
    assert rebuilt.lookup("aceite", normalization="n") == cache.lookup("aceite", normalization="n")
    assert rebuilt.lookup("cemento", normalization="n") is None
    assert cache.drain() == []


def test_the_eta_counts_records_read_not_rows_kept() -> None:
    assert export_run.eta_seconds(total=1000, last=500, first=0, elapsed=10.0) == 10.0
    assert export_run.eta_seconds(total=1000, last=750, first=500, elapsed=10.0) == 10.0
    assert export_run.eta_seconds(total=1000, last=500, first=500, elapsed=10.0) == float("inf")


def _checkout(root: Path) -> Path:
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "data").mkdir()
    _write_corpus(root / "data" / "corpus.csv", _corpus_lines())
    (root / "rules.yaml").write_text(RULES, encoding="utf-8")
    return root


def _export_from(checkout: Path, out: Path) -> dict[str, bytes]:
    _export(out, ["--corpus", str(checkout / "data" / "corpus.csv")], checkout / "rules.yaml")
    return _files(out)


def test_an_export_records_no_path_that_names_the_machine_it_ran_on(tmp_path: Path) -> None:
    first = _export_from(_checkout(tmp_path / "alice" / "repo"), tmp_path / "out-a")
    second = _export_from(_checkout(tmp_path / "bob" / "work" / "repo"), tmp_path / "out-b")

    assert first == second
    parameters = json.loads(first["manifest.json"])["parameters"]
    assert parameters["input"]["path"] == "data/corpus.csv"
    assert parameters["intake_rules"]["path"] == "rules.yaml"
    assert parameters["taxonomy"]["path"] == TAXONOMY
    for text in (first["manifest.json"], first["CODEBOOK.md"]):
        for local in {str(tmp_path), str(tmp_path.resolve()), str(ROOT), str(Path.home())}:
            assert local.encode() not in text


def test_an_input_outside_any_working_tree_is_recorded_by_its_name(
    tmp_path: Path, corpus: Path, rules: Path
) -> None:
    _export(tmp_path / "out", ["--corpus", str(corpus)], rules)

    parameters = json.loads((tmp_path / "out" / "manifest.json").read_text())["parameters"]
    assert parameters["input"]["path"] == "corpus.csv"
    assert parameters["intake_rules"]["path"] == "rules.yaml"
