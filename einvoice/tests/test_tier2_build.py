import json
from datetime import date

import pytest

from einvoice.corpus import LabeledExample
from einvoice.indexes import read_index
from einvoice.normalize import CONSERVATIVE
from einvoice.tests.test_tier2_classifier import FakeEncoder
from einvoice.tier2_build import BuildError, build_index
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
A = TAXONOMY.categories[0].id
B = TAXONOMY.categories[1].id


class FakeModel:
    class manifest:
        model_id = "fake/encoder"
        dimension = 3
        passage_prefix = ""
        query_prefix = ""

    def digest(self):
        return "d" * 64


def _examples(known_repeat=6, filler_count=10):
    words = list(FakeEncoder.VECTORS)
    known = [
        LabeledExample(description=word, category=category)
        for category in (A, B)
        for word in words
        for _ in range(known_repeat)
    ]
    filler = [
        LabeledExample(description=f"filler-{i:03d}", category=category)
        for category in (A, B)
        for i in range(filler_count)
    ]
    return known + filler


def _build(tmp_path, examples=None, **kwargs):
    return build_index(
        examples if examples is not None else _examples(),
        out_dir=tmp_path / "index",
        embedding_model=FakeModel(),
        encoder=FakeEncoder(),
        taxonomy=TAXONOMY,
        normalization=CONSERVATIVE,
        build_date=date(2026, 9, 10),
        **kwargs,
    )


def test_a_built_index_reads_back_through_the_format(tmp_path):
    index = _build(tmp_path)

    again = read_index(index.root)
    again.verify_artifacts()
    again.verify_taxonomy(TAXONOMY.version)
    assert again.manifest.example_count == len(again.load_examples())
    assert again.load_vectors().shape == (again.manifest.example_count, 3)


def test_the_holdout_is_not_in_the_index(tmp_path):
    index = _build(tmp_path)

    indexed = {(row["normalized"], row["category"]) for row in index.load_examples()}
    holdout = {(row["normalized"], row["category"]) for row in index.holdout_rows()}

    assert holdout
    assert not (indexed & holdout)


def test_the_calibration_slice_is_not_in_the_index_either(tmp_path):
    index = _build(tmp_path, calibration_fraction=0.2, holdout_fraction=0.2)
    training = index.manifest.training

    assert training["calibration_count"] > 0
    assert (
        training["indexed_count"] + training["calibration_count"] + training["holdout_count"]
        == training["corpus_count"]
    )


def test_the_manifest_counts_the_categories_no_slice_could_draw_from(tmp_path):
    single_group = TAXONOMY.categories[2].id
    two_groups = TAXONOMY.categories[3].id
    examples = (
        _examples()
        + [
            LabeledExample(description="one description only", category=single_group)
            for _ in range(30)
        ]
        + [LabeledExample(description="the smaller group", category=two_groups)]
        + [LabeledExample(description="the larger group", category=two_groups) for _ in range(3)]
    )

    index = _build(tmp_path, examples=examples, calibration_fraction=0.25, holdout_fraction=0.10)
    training = index.manifest.training

    assert single_group in index.manifest.categories
    assert two_groups in index.manifest.categories
    assert len(index.manifest.categories) == 4
    assert training["categories_without_calibration_rows"] == 1
    assert training["categories_without_holdout_rows"] == 2


def test_the_calibration_slice_shares_no_content_with_the_index():
    from einvoice.splits import content_key, split_by_content

    parts = split_by_content(
        _examples(),
        normalization=CONSERVATIVE,
        fractions={"calibration": 0.25, "holdout": 0.10},
        seed=0,
    )
    indexed = {content_key(CONSERVATIVE, example) for example in parts["remainder"]}
    calibration = {content_key(CONSERVATIVE, example) for example in parts["calibration"]}

    assert calibration
    assert not (indexed & calibration)


def test_fractions_that_leave_no_remainder_are_refused():
    from einvoice.splits import SplitError, split_by_content

    with pytest.raises(SplitError, match="leave a remainder"):
        split_by_content(
            _examples(),
            normalization=CONSERVATIVE,
            fractions={"calibration": 0.6, "holdout": 0.5},
            seed=0,
        )


def _one_dominant_group(dominant_rows, singletons):
    examples = [LabeledExample(description="dominant", category=A)] * dominant_rows
    examples += [
        LabeledExample(description=f"small-{i:02d}", category=A) for i in range(singletons)
    ]
    return examples


def test_an_oversized_group_is_declined_rather_than_drawn_into_a_slice():
    from einvoice.splits import split_by_content

    parts = split_by_content(
        _one_dominant_group(dominant_rows=100, singletons=6),
        normalization=CONSERVATIVE,
        fractions={"calibration": 0.10},
        seed=0,
    )

    assert sorted(example.description for example in parts["calibration"]) == [
        f"small-{i:02d}" for i in range(6)
    ]
    assert [example.description for example in parts["remainder"]] == ["dominant"] * 100


def test_a_declined_group_does_not_end_the_draw_that_declined_it():
    from einvoice.splits import split_by_content

    parts = split_by_content(
        _one_dominant_group(dominant_rows=100, singletons=20),
        normalization=CONSERVATIVE,
        fractions={"calibration": 0.05, "holdout": 0.05},
        seed=0,
    )

    assert len(parts["calibration"]) == 6
    assert len(parts["holdout"]) == 6
    drawn = parts["calibration"] + parts["holdout"]
    assert "dominant" not in {example.description for example in drawn}


def test_the_text_is_normalized_before_it_is_encoded(tmp_path):
    index = _build(
        tmp_path,
        examples=[LabeledExample(description="  ARROZ   BLANCO  ", category=A)] * 4,
        calibration_fraction=0.0,
        holdout_fraction=0.0,
    )

    assert {row["normalized"] for row in index.load_examples()} == {"arroz blanco"}


def test_the_version_is_derived_from_what_decides_an_answer(tmp_path):
    first = _build(tmp_path / "a", calibration_fraction=0.0)
    same = _build(tmp_path / "b", calibration_fraction=0.0)
    wider = _build(tmp_path / "c", top_n=3, calibration_fraction=0.0)

    assert first.manifest.version == same.manifest.version
    assert first.manifest.version != wider.manifest.version


def test_the_version_moves_when_the_build_date_moves(tmp_path):
    first = _build(tmp_path / "a")
    later = build_index(
        _examples(),
        out_dir=tmp_path / "b",
        embedding_model=FakeModel(),
        encoder=FakeEncoder(),
        taxonomy=TAXONOMY,
        normalization=CONSERVATIVE,
        build_date=date(2026, 9, 11),
    )

    assert first.manifest.version != later.manifest.version


def test_the_version_differs_only_when_the_calibration_map_differs():
    import numpy

    from einvoice.tier2_build import _version

    inputs = {
        "name": "tier2.index",
        "embedding_digest": "d" * 64,
        "normalization_fingerprint_value": "n" * 64,
        "taxonomy_version": "v1",
        "top_n": 25,
        "min_similarity": 0.0,
        "vectors": numpy.zeros((4, 3), dtype=numpy.float32),
        "labels": ["a", "a", "b", "b"],
        "calibration_fraction": 0.1,
        "holdout_fraction": 0.1,
        "seed": 0,
        "build_date": date(2026, 9, 10),
    }
    knots = {"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 0.5]}

    uncalibrated = _version(calibration=None, **inputs)
    calibrated = _version(calibration=knots, **inputs)
    reproduced = _version(calibration=None, **inputs)

    assert uncalibrated != calibrated
    assert uncalibrated == reproduced


def test_a_calibrated_rebuild_reproduces_its_version(tmp_path):
    first = _build(tmp_path / "a", calibration_fraction=0.25)
    again = _build(tmp_path / "b", calibration_fraction=0.25)

    assert first.manifest.calibration is not None
    assert first.manifest.version == again.manifest.version


def test_the_manifest_names_the_categories_no_example_reaches(tmp_path):
    index = _build(tmp_path)

    unreachable = set(index.manifest.unreachable_category_ids)
    assert A not in unreachable
    assert len(unreachable) == len(TAXONOMY.categories) - 2


def test_building_into_a_non_empty_directory_is_refused(tmp_path):
    (tmp_path / "index").mkdir(parents=True)
    (tmp_path / "index" / "embeddings.npy").write_bytes(b"an earlier build")

    with pytest.raises(BuildError, match="is not empty"):
        _build(tmp_path)


def test_a_corpus_too_small_to_index_is_refused(tmp_path):
    with pytest.raises(BuildError, match="examples"):
        _build(tmp_path, examples=[LabeledExample(description="arroz", category=A)])


def test_a_slice_that_cannot_be_drawn_without_emptying_the_index_is_refused(tmp_path):
    examples = [LabeledExample(description="arroz", category=A)] * 2 + [
        LabeledExample(description="blanco", category=A)
    ] * 2

    with pytest.raises(BuildError, match=r"holdout_fraction=0.1 drew no rows") as refusal:
        _build(tmp_path, examples=examples, calibration_fraction=0.3, holdout_fraction=0.1)

    assert "held back so the index cannot be left empty" in str(refusal.value)
    assert "farther past its target" in str(refusal.value)
    assert not (tmp_path / "index").exists()


def test_a_calibration_slice_with_no_fittable_calibrator_is_refused(tmp_path):
    examples = [LabeledExample(description="arroz blanco", category=A) for _ in range(20)]
    examples += [LabeledExample(description=f"filler-{i:03d}", category=A) for i in range(20)]

    with pytest.raises(BuildError, match="no calibrator could be fitted"):
        _build(tmp_path, examples=examples, calibration_fraction=0.5, holdout_fraction=0.0)

    assert (tmp_path / "index").exists()
    assert not any((tmp_path / "index").iterdir())


def test_a_built_index_carries_a_parity_fixture_that_verifies(tmp_path):
    from einvoice.tier2 import Tier2IndexClassifier

    index = _build(tmp_path, parity_count=5)
    assert index.manifest.parity_count > 0

    read = read_index(index.root)
    read.verify_parity(
        Tier2IndexClassifier(read, FakeEncoder(), read.load_vectors(), read.load_examples())
    )


def test_a_parity_count_of_zero_is_a_legal_build_with_an_empty_fixture(tmp_path):
    index = _build(tmp_path, parity_count=0)

    assert index.manifest.parity_count == 0
    assert index.parity_rows() == []


def test_the_parity_fixture_spans_more_than_one_category_on_a_multi_category_corpus(tmp_path):
    import hashlib

    import numpy

    class ManyTextsEncoder:
        def encode_queries(self, texts):
            return self._encode(texts)

        def encode_passages(self, texts):
            return self._encode(texts)

        def _encode(self, texts):
            rows = []
            for text in texts:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                vector = numpy.frombuffer(digest[:12], dtype=numpy.uint8).astype(numpy.float32)
                norm = numpy.linalg.norm(vector)
                rows.append(vector / norm if norm else vector)
            return numpy.asarray(rows, dtype=numpy.float32)

    class ManyTextsModel:
        class manifest:
            model_id = "fake/many-texts"
            dimension = 12
            passage_prefix = ""
            query_prefix = ""

        def digest(self):
            return "e" * 64

    categories = [category.id for category in TAXONOMY.categories[:6]]
    examples = [
        LabeledExample(description=f"desc-{i}-{j}", category=category)
        for i, category in enumerate(categories)
        for j in range(40)
        for _ in range(60)
    ]

    index = build_index(
        examples,
        out_dir=tmp_path / "index",
        embedding_model=ManyTextsModel(),
        encoder=ManyTextsEncoder(),
        taxonomy=TAXONOMY,
        normalization=CONSERVATIVE,
        build_date=date(2026, 9, 10),
        calibration_fraction=0.0,
        holdout_fraction=0.10,
        parity_count=200,
    )

    holdout_category_by_text = {row["normalized"]: row["category"] for row in index.holdout_rows()}
    parity_texts = {row["normalized"] for row in index.parity_rows()}
    input_categories = {holdout_category_by_text[text] for text in parity_texts}

    assert len(parity_texts) > 4
    assert len(input_categories) > 1


def test_a_built_index_carries_a_calibrator_fit_on_its_own_slice(tmp_path):
    index = _build(tmp_path, calibration_fraction=0.25)

    calibration = index.manifest.calibration
    assert calibration is not None
    assert calibration["method"] == "isotonic"
    assert calibration["x"] == sorted(calibration["x"])


def test_parity_is_recorded_against_the_calibrated_classifier(tmp_path):
    from einvoice.tier2 import Tier2IndexClassifier

    index = _build(tmp_path, calibration_fraction=0.25, parity_count=10)
    assert index.manifest.calibration is not None

    read = read_index(index.root)
    read.verify_parity(
        Tier2IndexClassifier(read, FakeEncoder(), read.load_vectors(), read.load_examples())
    )


def test_a_built_index_loads_through_load_tier2_and_classifies(tmp_path):
    from einvoice.embeddings import (
        EMBEDDING_MANIFEST_NAME,
        MODEL_NAME,
        PROBES_NAME,
        TOKENIZER_NAME,
        OnnxTextEncoder,
        read_embedding_model,
        sha256_file,
    )
    from einvoice.tests.test_embeddings import (
        DIMENSION as ENCODER_DIMENSION,
    )
    from einvoice.tests.test_embeddings import (
        _manifest_payload,
        _write_onnx_model,
        _write_tokenizer,
    )
    from einvoice.tier2 import load_tier2

    embedding_root = tmp_path / "embedding-model"
    embedding_root.mkdir()
    _write_tokenizer(embedding_root)
    _write_onnx_model(embedding_root)
    payload = _manifest_payload(
        dimension=ENCODER_DIMENSION,
        pad_token="<pad>",
        query_prefix="",
        passage_prefix="",
        artifacts={
            MODEL_NAME: sha256_file(embedding_root / MODEL_NAME),
            TOKENIZER_NAME: sha256_file(embedding_root / TOKENIZER_NAME),
        },
    )
    (embedding_root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    (embedding_root / PROBES_NAME).write_text("", encoding="utf-8")

    model = read_embedding_model(embedding_root)
    encoder = OnnxTextEncoder(model)

    examples = [LabeledExample(description="arroz", category=A) for _ in range(6)] + [
        LabeledExample(description="blanco", category=B) for _ in range(6)
    ]
    index = build_index(
        examples,
        out_dir=tmp_path / "index",
        embedding_model=model,
        encoder=encoder,
        taxonomy=TAXONOMY,
        normalization=CONSERVATIVE,
        build_date=date(2026, 9, 10),
        calibration_fraction=0.0,
        holdout_fraction=0.0,
    )

    classifier = load_tier2(
        index.root,
        embedding_root,
        taxonomy_version=TAXONOMY.version,
        normalization=CONSERVATIVE,
    )

    arroz = classifier.classify("arroz", {})
    blanco = classifier.classify("blanco", {})

    assert arroz and arroz[0].category == A
    assert blanco and blanco[0].category == B
