import json
import re

import pytest

from einvoice.corpus import read_labeled_corpus
from labeling.corpus_out import (
    EXISTING_SOURCES,
    LLM_LABEL_SOURCE,
    RULE_LABEL_SOURCE,
    Labeled,
    write_corpus,
    write_out_of_scope,
)
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def test_output_round_trips_through_the_existing_corpus_reader(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus(
        path,
        [
            Labeled(
                key="aceite de oliva",
                description="ACEITE DE OLIVA 500ML",
                category="aceites_y_grasas",
                source=LLM_LABEL_SOURCE,
            )
        ],
    )
    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)
    assert [(e.description, e.category) for e in examples] == [
        ("ACEITE DE OLIVA 500ML", "aceites_y_grasas")
    ]


def test_the_provenance_values_are_distinct_from_the_four_that_exist():
    assert {"manual_label", "synthetic", "hitl_review", "expert_audit"} == EXISTING_SOURCES
    assert LLM_LABEL_SOURCE not in EXISTING_SOURCES
    assert RULE_LABEL_SOURCE not in EXISTING_SOURCES
    assert RULE_LABEL_SOURCE != LLM_LABEL_SOURCE


def test_a_rule_labelled_row_is_distinguishable_from_a_model_labelled_one(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus(
        path,
        [
            Labeled("flete", "FLETE AEREO", "servicios_de_transporte", RULE_LABEL_SOURCE),
            Labeled("arroz", "ARROZ PREM", "alimentos", LLM_LABEL_SOURCE),
        ],
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["source"] for r in rows] == [RULE_LABEL_SOURCE, LLM_LABEL_SOURCE]


def test_an_out_of_scope_row_may_not_carry_a_category():
    with pytest.raises(ValueError, match="out of scope"):
        Labeled("x", "x", "alimentos", RULE_LABEL_SOURCE, out_of_scope=True)


def test_an_in_scope_row_must_carry_a_category():
    with pytest.raises(ValueError, match="needs a category"):
        Labeled("x", "x", None, LLM_LABEL_SOURCE)


def test_out_of_scope_rows_are_written_to_their_own_file(tmp_path):
    corpus, aside = tmp_path / "corpus.jsonl", tmp_path / "out-of-scope.jsonl"
    rows = [
        Labeled("arroz", "ARROZ", "alimentos", LLM_LABEL_SOURCE),
        Labeled(
            "descuento",
            "DESCUENTO",
            None,
            RULE_LABEL_SOURCE,
            out_of_scope=True,
            reason="early-payment-discount",
        ),
    ]
    write_corpus(corpus, [r for r in rows if not r.out_of_scope])
    write_out_of_scope(aside, [r for r in rows if r.out_of_scope])
    assert len(corpus.read_text(encoding="utf-8").strip().splitlines()) == 1
    assert json.loads(aside.read_text(encoding="utf-8"))["reason"] == "early-payment-discount"


def test_writing_an_out_of_scope_row_into_the_corpus_is_refused(tmp_path):
    row = Labeled("x", "x", None, RULE_LABEL_SOURCE, out_of_scope=True)
    with pytest.raises(ValueError, match="out-of-scope row"):
        write_corpus(tmp_path / "corpus.jsonl", [row])


def test_an_unknown_category_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no_such_category"):
        write_corpus(
            tmp_path / "c.jsonl",
            [Labeled("x", "x", "no_such_category", LLM_LABEL_SOURCE)],
            taxonomy=TAXONOMY,
        )


def test_a_blank_description_is_refused():
    with pytest.raises(ValueError, match="blank description"):
        Labeled("x", "   ", "alimentos", LLM_LABEL_SOURCE)


def test_the_round_trip_count_matches_what_was_written(tmp_path):
    path = tmp_path / "corpus.jsonl"
    written = write_corpus(
        path,
        [
            Labeled("a", "ARROZ", "alimentos", LLM_LABEL_SOURCE),
            Labeled("b", "ACEITE", "aceites_y_grasas", LLM_LABEL_SOURCE),
        ],
    )
    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)
    assert len(list(examples)) == written


def test_a_bad_row_leaves_no_file_at_all(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        Labeled("a", "ARROZ", "alimentos", LLM_LABEL_SOURCE),
        Labeled("b", "ACEITE", "aceites_y_grasas", LLM_LABEL_SOURCE),
        Labeled("c", "X", "no_such_category", LLM_LABEL_SOURCE),
    ]
    with pytest.raises(ValueError, match="no_such_category"):
        write_corpus(path, rows, taxonomy=TAXONOMY)
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_an_unencodable_description_leaves_no_file(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        Labeled("a", "ARROZ", "alimentos", LLM_LABEL_SOURCE),
        Labeled("b", "BAD \ud800 SURROGATE", "alimentos", LLM_LABEL_SOURCE),
    ]
    with pytest.raises(UnicodeEncodeError):
        write_corpus(path, rows)
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_an_in_scope_row_may_not_be_written_out_of_scope(tmp_path):
    row = Labeled("x", "x", "alimentos", LLM_LABEL_SOURCE)
    with pytest.raises(ValueError, match="not out of scope"):
        write_out_of_scope(tmp_path / "out-of-scope.jsonl", [row])


def test_synthetic_source_is_refused():
    with pytest.raises(ValueError, match="synthetic"):
        Labeled("x", "x", "alimentos", "synthetic")


def test_an_existing_reviewed_examples_source_is_refused():
    for value in EXISTING_SOURCES:
        with pytest.raises(ValueError, match=re.escape(value)):
            Labeled("x", "x", "alimentos", value)


def test_a_blank_source_is_refused():
    with pytest.raises(ValueError, match="blank source"):
        Labeled("x", "x", "alimentos", "")


def test_a_rule_or_llm_source_is_accepted():
    Labeled("x", "x", "alimentos", RULE_LABEL_SOURCE)
    Labeled("x", "x", "alimentos", LLM_LABEL_SOURCE)


def test_a_rows_group_id_is_written_when_present(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus(
        path,
        [
            Labeled("arroz", "ARROZ", "alimentos", LLM_LABEL_SOURCE, group=42),
            Labeled("papel", "PAPEL", "alimentos", LLM_LABEL_SOURCE),
        ],
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["group"] == 42
    assert "group" not in rows[1]
