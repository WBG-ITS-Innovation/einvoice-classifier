import json

import pytest

from einvoice.corpus import (
    MIN_TOKENS,
    CorpusError,
    LabeledExample,
    cap_per_category,
    prepare_examples,
    read_labeled_corpus,
)
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
FIRST = TAXONOMY.categories[0]
SECOND = TAXONOMY.categories[1]


def _csv(tmp_path, rows, header="description,category"):
    path = tmp_path / "corpus.csv"
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_a_csv_of_descriptions_and_categories_reads(tmp_path):
    path = _csv(tmp_path, [f"arroz blanco,{FIRST.id}", f"papel bond,{SECOND.id}"])

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    assert [e.description for e in examples] == ["arroz blanco", "papel bond"]
    assert [e.category for e in examples] == [FIRST.id, SECOND.id]


def test_a_jsonl_corpus_reads_the_same_way(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"description": "arroz blanco", "category": FIRST.id}) + "\n",
        encoding="utf-8",
    )

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    assert examples == [LabeledExample(description="arroz blanco", category=FIRST.id)]


def test_a_rows_own_source_survives_the_reader(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {"description": "flete aereo", "category": FIRST.id, "source": "rule_label"}
                ),
                json.dumps(
                    {"description": "arroz premium", "category": FIRST.id, "source": "llm_label"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    assert [e.source for e in examples] == ["rule_label", "llm_label"]


def test_a_row_with_no_source_field_falls_back_to_the_parameter(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"description": "arroz blanco", "category": FIRST.id}) + "\n",
        encoding="utf-8",
    )

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY, source="bulk_import")

    assert examples[0].source == "bulk_import"


def test_a_category_outside_the_taxonomy_is_refused_by_name(tmp_path):
    path = _csv(tmp_path, ["arroz blanco,no_such_category"])

    with pytest.raises(CorpusError, match="no_such_category"):
        read_labeled_corpus(path, taxonomy=TAXONOMY)


def test_a_source_code_label_resolves_to_a_category_id(tmp_path):
    path = _csv(tmp_path, [f"arroz blanco,{FIRST.source_code}"], header="description,cod")

    examples = read_labeled_corpus(
        path, taxonomy=TAXONOMY, category_column="cod", label_kind="source_code"
    )

    assert examples[0].category == FIRST.id


def test_a_source_code_label_read_as_an_id_is_refused(tmp_path):
    path = _csv(tmp_path, [f"arroz blanco,{FIRST.source_code}"])

    with pytest.raises(CorpusError, match=str(FIRST.source_code)):
        read_labeled_corpus(path, taxonomy=TAXONOMY)


def test_an_unknown_label_kind_is_refused(tmp_path):
    path = _csv(tmp_path, [f"arroz,{FIRST.id}"])

    with pytest.raises(ValueError, match="label_kind"):
        read_labeled_corpus(path, taxonomy=TAXONOMY, label_kind="unspsc")


def test_a_missing_column_names_the_columns_the_file_has(tmp_path):
    path = _csv(tmp_path, [f"arroz,{FIRST.id}"], header="texto,categoria")

    with pytest.raises(CorpusError, match="texto"):
        read_labeled_corpus(path, taxonomy=TAXONOMY)


def test_an_empty_description_is_dropped_rather_than_indexed(tmp_path):
    path = _csv(tmp_path, [f",{FIRST.id}", f"arroz,{FIRST.id}"])

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    assert [e.description for e in examples] == ["arroz"]


def test_the_per_category_cap_is_applied_per_category(tmp_path):
    rows = [f"a{i},{FIRST.id}" for i in range(10)] + [f"b{i},{SECOND.id}" for i in range(3)]
    path = _csv(tmp_path, rows)

    examples = cap_per_category(read_labeled_corpus(path, taxonomy=TAXONOMY), 4)

    counts = {}
    for example in examples:
        counts[example.category] = counts.get(example.category, 0) + 1
    assert counts == {FIRST.id: 4, SECOND.id: 3}


def test_the_cap_samples_the_same_rows_for_the_same_seed(tmp_path):
    rows = [f"a{i},{FIRST.id}" for i in range(50)]
    path = _csv(tmp_path, rows)
    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    first = cap_per_category(examples, 5, seed=7)
    again = cap_per_category(examples, 5, seed=7)
    other = cap_per_category(examples, 5, seed=8)

    assert first == again
    assert first != other


def _example(description, category):
    return LabeledExample(description=description, category=category)


def test_a_text_under_two_categories_is_dropped_from_both():
    kept, counts = prepare_examples(
        [
            _example("cinta adhesiva transparente", FIRST.id),
            _example("cinta adhesiva transparente", SECOND.id),
            _example("arroz blanco selecto", FIRST.id),
        ]
    )

    assert [e.description for e in kept] == ["arroz blanco selecto"]
    assert counts.conflicting == 2


def test_a_description_under_three_tokens_after_cleaning_is_dropped():
    kept, counts = prepare_examples(
        [_example("varios", FIRST.id), _example("arroz blanco selecto", FIRST.id)]
    )

    assert [e.description for e in kept] == ["arroz blanco selecto"]
    assert counts.short == 1
    assert MIN_TOKENS == 3


def test_the_cleaning_decides_what_is_short_not_the_raw_text():
    kept, counts = prepare_examples([_example("tornillo - -", FIRST.id)])

    assert kept == []
    assert counts.short == 1


def test_a_repeated_text_and_category_is_kept_once():
    kept, counts = prepare_examples(
        [
            _example("arroz blanco selecto", FIRST.id),
            _example("arroz blanco selecto", FIRST.id),
        ]
    )

    assert len(kept) == 1
    assert counts.duplicate == 1


def test_two_spellings_that_clean_to_one_text_collapse():
    kept, _ = prepare_examples(
        [
            _example("Cafe con leche caliente", FIRST.id),
            _example("CAFE CON LECHE CALIENTE", FIRST.id),
        ]
    )

    assert len(kept) == 1


def test_conflicts_are_counted_over_short_rows_too():
    kept, counts = prepare_examples([_example("pepino", FIRST.id), _example("pepino", SECOND.id)])

    assert kept == []
    assert counts.conflicting == 2
    assert counts.short == 0


def test_the_counts_account_for_every_row_read():
    kept, counts = prepare_examples(
        [
            _example("cinta adhesiva transparente", FIRST.id),
            _example("cinta adhesiva transparente", SECOND.id),
            _example("varios", FIRST.id),
            _example("arroz blanco selecto", FIRST.id),
            _example("arroz blanco selecto", FIRST.id),
        ]
    )

    assert counts.read == 5
    assert counts.conflicting + counts.short + counts.duplicate + counts.kept == counts.read
    assert counts.kept == len(kept)


def test_the_cap_keeps_at_most_its_limit_per_category():
    examples = [_example(f"articulo numero {n}", FIRST.id) for n in range(10)]
    examples += [_example(f"servicio numero {n}", SECOND.id) for n in range(3)]

    kept = cap_per_category(examples, 4, seed=0)

    assert sum(1 for e in kept if e.category == FIRST.id) == 4
    assert sum(1 for e in kept if e.category == SECOND.id) == 3


def test_the_cap_runs_after_the_preparation_so_a_category_fills_its_quota():
    examples = [_example(f"articulo numero {n}", FIRST.id) for n in range(10)]
    examples += [_example("varios", FIRST.id) for _ in range(90)]

    prepared, _ = prepare_examples(examples)
    right_way = cap_per_category(prepared, 4, seed=0)

    wrong_way, _ = prepare_examples(cap_per_category(examples, 4, seed=0))

    assert len(right_way) == 4
    assert len(wrong_way) < 4


def test_the_reader_no_longer_caps():
    import inspect

    parameters = inspect.signature(read_labeled_corpus).parameters
    assert "max_per_category" not in parameters
    assert "seed" not in parameters


def test_a_corpus_row_carries_its_near_duplicate_group(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        json.dumps({"description": "toros de lidia fina", "category": FIRST.id, "group": 7})
        + "\n"
        + json.dumps({"description": "tela de algodon fina", "category": SECOND.id})
        + "\n",
        encoding="utf-8",
    )

    examples = read_labeled_corpus(path, taxonomy=TAXONOMY)

    assert {e.description: e.group for e in examples} == {
        "toros de lidia fina": "7",
        "tela de algodon fina": None,
    }


def test_a_lower_token_floor_keeps_a_one_word_line():
    examples = [
        LabeledExample(description="llavero", category=FIRST.id),
        LabeledExample(description="tela de algodon fina", category=SECOND.id),
    ]

    default, _ = prepare_examples(examples)
    kept, counts = prepare_examples(examples, min_tokens=1)

    assert [e.description for e in default] == ["tela de algodon fina"]
    assert [e.description for e in kept] == ["llavero", "tela de algodon fina"]
    assert counts.short == 0


def test_a_token_floor_below_one_is_refused():
    with pytest.raises(ValueError, match="min_tokens must be at least 1"):
        prepare_examples([], min_tokens=0)
