import json

import pyarrow as pa
import pytest

from preprocessor import canonical_measure as m


@pytest.mark.parametrize(
    "raw, family, status, canonical",
    [
        ("   ", "empty", m.STATUS_EMPTY, ""),
        ("12345", "numeric_only", m.STATUS_NUMERIC, ""),
        ("123-45 / 6.7", "numeric_only", m.STATUS_NUMERIC, ""),
        ("Cargo por servicio 000009370012345", "bank-service-charge", m.STATUS_TEMPLATE, ""),
        (
            "Vehiculos de Motor (125000012345)",
            "vehiculo_referencia",
            m.STATUS_TIER1,
            "vehiculos de motor",
        ),
        ("Arroz fardo 25 lbs", None, m.STATUS_TIER1, "arroz fardo lb"),
        ("Fecha: 2025", None, m.STATUS_EMPTY, ""),
    ],
)
def test_route(raw, family, status, canonical):
    assert m.route(raw)[:3] == (family, status, canonical)


def _corpus(tmp_path, records):
    path = tmp_path / "items.csv"
    path.write_bytes("\r\n".join(records).encode("utf-8"))
    return path


RECORDS = [
    "Arroz fardo 25 lbs",
    "arroz 10 libras",
    "Cargo por servicio 0001",
    "",
    "12345",
    "Leche 1 litro",
]


def test_summary_counts(tmp_path):
    table, raw, fails = m.measure(_corpus(tmp_path, RECORDS), workers=1, batch_size=2)
    summary = m.summarize(table, fails)

    assert raw.to_pylist() == RECORDS
    assert summary["status_counts"] == {
        m.STATUS_TIER1: 3,
        m.STATUS_TEMPLATE: 1,
        m.STATUS_NUMERIC: 1,
        m.STATUS_EMPTY: 1,
    }
    assert summary["templates_by_family"] == {"bank-service-charge": 1}
    assert summary["distinct_canonical_forms"] == 3


def test_compare_reports_only_the_records_that_changed(tmp_path):
    table, raw, _ = m.measure(_corpus(tmp_path, RECORDS), workers=1)
    old = table.set_column(
        2, "canonical", pa.array(["arroz fardo lb", "arroz lb", "", "", "", "leche litro"])
    )

    result = m.compare(old, table, raw, n_examples=5)

    assert result["records_changed"] == result["canonical_changed_tier1"] == 1
    assert result["family_changed"] == result["status_changed"] == 0
    assert result["top_transitions"] == [("leche litro", "leche lt", 1)]
    assert result["examples"][0]["raw"] == "Leche 1 litro"


def test_main_saves_then_compares_to_no_change(tmp_path):
    corpus = _corpus(tmp_path, RECORDS)
    saved = tmp_path / "before.parquet"
    out = tmp_path / "report.json"

    m.main(["--corpus", str(corpus), "--workers", "1", "--save", str(saved)])
    m.main(["--corpus", str(corpus), "--workers", "1", "--compare", str(saved), "--json", str(out)])

    comparison = json.loads(out.read_text())["comparison"]
    assert comparison["records_changed"] == 0
    assert comparison["distinct_forms_delta"] == 0


def test_compare_refuses_tables_of_different_corpora(tmp_path):
    table, raw, _ = m.measure(_corpus(tmp_path, RECORDS), workers=1)

    with pytest.raises(SystemExit, match="has 5 rows, this run has 6"):
        m.compare(table.slice(0, 5), table, raw)


def test_build_mojibake_vocabulary_keeps_the_best_spelling_over_the_floor(tmp_path):
    corpus = _corpus(
        tmp_path, ["PANTAL¿N azul", "pantalon negro", "pantalon gris", "pantalin", "PI¿A", "pinna"]
    )

    vocab = m.build_mojibake_vocabulary(corpus, min_count=2, workers=1)

    assert vocab == {"pantalon": 2}
    out = tmp_path / "vocab.tsv"
    m.write_vocabulary(vocab, out, "items.csv", 2)
    assert m.canonical._read_vocabulary(out) == vocab
