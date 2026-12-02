from __future__ import annotations

import json
from pathlib import Path

import pandas
import pytest

from taxonomy.schema import Category, Taxonomy
from training.procurement_corpus import (
    DELIMITER,
    ExtractionError,
    extract,
    read_crosswalk,
    write_jsonl,
)

_COLUMNS = [
    "codigo_proceso",
    "fecha_publicacion",
    "familia_unspsc",
    "clase_unspsc",
    "subclase_unspsc",
    "descripcion_articulo",
    "cuenta_presupuestaria",
    "descripcion_usuario",
    "cantidad",
    "unidad_medida",
    "precio_unitario_estimado",
    "precio_total_estimado",
]


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        version="v1",
        categories=[
            Category(
                id="animales_vivos",
                name="Animales vivos",
                description="Animales vivos",
                source_code=1,
            ),
            Category(
                id="material_textil",
                name="Material textil",
                description="Material textil",
                source_code=5,
            ),
        ],
    )


def _write_corpus(path: Path, rows: list[dict]) -> None:
    frame = pandas.DataFrame([{c: row.get(c, "") for c in _COLUMNS} for row in rows])
    frame.to_csv(path, sep=DELIMITER, index=False)


def _write_workbook(path: Path, pairs: list[tuple[int, int]]) -> None:
    pandas.DataFrame(
        [
            {"COD_CATEGORIA_PROP": code, "DESCRIPCION_CATEGORIA_PROP": "x", "clase_unspsc": unspsc}
            for code, unspsc in pairs
        ]
    ).to_excel(path, sheet_name="match-6-digitos", index=False)


def test_the_crosswalk_maps_an_unspsc_class_to_a_category_source_code(tmp_path):
    workbook = tmp_path / "crosswalk.xlsx"
    _write_workbook(workbook, [(1, 10101500), (5, 11121600)])

    assert read_crosswalk(workbook) == {10101500: "1", 11121600: "5"}


def test_a_workbook_without_the_join_columns_is_refused(tmp_path):
    workbook = tmp_path / "wrong.xlsx"
    pandas.DataFrame([{"something_else": 1}]).to_excel(
        workbook, sheet_name="match-6-digitos", index=False
    )

    with pytest.raises(ExtractionError, match="clase_unspsc"):
        read_crosswalk(workbook)


def test_extraction_prefers_the_user_description_and_falls_back_to_the_article(tmp_path):
    corpus = tmp_path / "corpus.csv"
    _write_corpus(
        corpus,
        [
            {
                "clase_unspsc": 10101500,
                "descripcion_usuario": "toros de lidia",
                "descripcion_articulo": "ganado",
            },
            {
                "clase_unspsc": 10101500,
                "descripcion_usuario": "",
                "descripcion_articulo": "cabras lecheras",
            },
        ],
    )

    examples, counts = extract(corpus, {10101500: "1"}, _taxonomy())

    assert [e.description for e in examples] == ["toros de lidia", "cabras lecheras"]
    assert counts.fell_back == 1
    assert counts.kept == 2


def test_extraction_resolves_the_label_through_the_taxonomys_source_code(tmp_path):
    corpus = tmp_path / "corpus.csv"
    _write_corpus(corpus, [{"clase_unspsc": 11121600, "descripcion_usuario": "tela de algodon"}])

    examples, _ = extract(corpus, {11121600: "5"}, _taxonomy())

    assert [e.category for e in examples] == ["material_textil"]


def test_a_class_the_crosswalk_does_not_carry_is_dropped_and_counted(tmp_path):
    corpus = tmp_path / "corpus.csv"
    _write_corpus(
        corpus,
        [
            {"clase_unspsc": 10101500, "descripcion_usuario": "toros"},
            {"clase_unspsc": 99999999, "descripcion_usuario": "algo raro"},
        ],
    )

    examples, counts = extract(corpus, {10101500: "1"}, _taxonomy())

    assert len(examples) == 1
    assert counts.unmapped == 1


def test_a_source_code_the_taxonomy_does_not_carry_raises(tmp_path):
    corpus = tmp_path / "corpus.csv"
    _write_corpus(corpus, [{"clase_unspsc": 10101500, "descripcion_usuario": "toros"}])

    with pytest.raises(ExtractionError, match="77"):
        extract(corpus, {10101500: "77"}, _taxonomy())


def test_a_row_with_no_text_in_either_column_is_dropped_and_counted(tmp_path):
    corpus = tmp_path / "corpus.csv"
    _write_corpus(
        corpus,
        [
            {"clase_unspsc": 10101500, "descripcion_usuario": "", "descripcion_articulo": ""},
            {"clase_unspsc": 10101500, "descripcion_usuario": "toros"},
        ],
    )

    examples, counts = extract(corpus, {10101500: "1"}, _taxonomy())

    assert len(examples) == 1
    assert counts.empty == 1


def test_written_rows_read_back_as_the_ids_the_taxonomy_carries(tmp_path):
    from einvoice.corpus import LabeledExample

    out = tmp_path / "prepared.jsonl"
    written = write_jsonl(
        [LabeledExample(description="toros de lidia", category="animales_vivos")], out
    )

    assert written == 1
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row == {"description": "toros de lidia", "category": "animales_vivos"}
