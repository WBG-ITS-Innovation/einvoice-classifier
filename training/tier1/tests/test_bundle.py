import csv
import json

import pytest

pytest.importorskip("sklearn")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from einvoice.bundles import SCHEMA, read_bundle
from einvoice.normalize import CONSERVATIVE, recorded_fingerprints
from einvoice.normalize import behaviour_fingerprint as normalization_behaviour_fingerprint
from preprocessor.tier1_cleaning import CLEANING_ID, behaviour_fingerprint, clean_text
from taxonomy.schema import load_taxonomy
from training.tier1.bundle import build_bundle

CORPUS = [
    ("cerdos ovejas ganado vacuno vivo", 1),
    ("ovejas vivas de granja", 1),
    ("ganado vacuno vivo en pie", 1),
    ("hilo de algodon tela de lino", 5),
    ("tela de algodon por metro", 5),
    ("hilo de poliester industrial", 5),
]


@pytest.fixture(scope="module")
def trained():
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=64, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return pipeline, encoder


@pytest.fixture
def bundle_dir(tmp_path, trained):
    pipeline, encoder = trained
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas", "Tela de algodón", "  ", "Folders\xa0verde"],
        out_root=tmp_path / "models" / "tier1",
        metrics={"accuracy": 1.0},
        training={"rows_trained": len(CORPUS)},
        divergence={"rate": 0.000386},
    )


def test_it_writes_the_three_files_a_bundle_has(bundle_dir):
    assert (bundle_dir / "pipeline.joblib").exists()
    assert (bundle_dir / "manifest.json").exists()
    assert (bundle_dir / "parity.jsonl").exists()


def test_the_bundle_reads_back_and_verifies(bundle_dir):
    bundle = read_bundle(bundle_dir)

    bundle.verify_artifacts()
    bundle.verify_cleaning({CLEANING_ID: behaviour_fingerprint()})
    bundle.verify_normalization(recorded_fingerprints(CONSERVATIVE))
    bundle.verify_taxonomy("v1")
    assert bundle.manifest.schema == SCHEMA


def test_the_class_arrays_map_the_models_index_to_taxonomy_ids(bundle_dir):
    manifest = read_bundle(bundle_dir).manifest

    assert manifest.source_codes == (1, 5)
    assert manifest.classes == ("animales_vivos", "material_textil")


def test_it_records_every_taxonomy_category_the_model_cannot_predict(bundle_dir):
    manifest = read_bundle(bundle_dir).manifest

    assert "terrenos_edificios_estructuras_y_vias" in manifest.unreachable_category_ids
    assert len(manifest.unreachable_category_ids) == 78
    assert not set(manifest.classes) & set(manifest.unreachable_category_ids)


def test_the_version_names_the_family_the_vocabulary_and_the_date(bundle_dir):
    version = read_bundle(bundle_dir).manifest.version

    assert version.startswith("lr-ovr-64-")
    assert bundle_dir.name == version


def test_the_version_changes_when_the_cleaning_changes(tmp_path, trained, monkeypatch):
    pipeline, encoder = trained
    common = {
        "pipeline": pipeline,
        "label_encoder": encoder,
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "raw_samples": ["Ovejas vivas"],
        "metrics": {},
        "training": {},
        "divergence": {},
    }
    first = build_bundle(out_root=tmp_path / "a", **common)
    monkeypatch.setattr("training.tier1.bundle.behaviour_fingerprint", lambda: "f" * 64)
    second = build_bundle(out_root=tmp_path / "b", **common)

    assert first.name != second.name


def test_the_version_changes_when_the_normalization_changes(tmp_path, trained, monkeypatch):
    pipeline, encoder = trained
    common = {
        "pipeline": pipeline,
        "label_encoder": encoder,
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "raw_samples": ["Ovejas vivas"],
        "metrics": {},
        "training": {},
        "divergence": {},
    }
    first = build_bundle(out_root=tmp_path / "a", **common)
    monkeypatch.setattr(
        "training.tier1.bundle.normalization_behaviour_fingerprint",
        lambda config: "f" * 64,
    )
    second = build_bundle(out_root=tmp_path / "b", **common)

    assert first.name != second.name


STOPWORDS = ["de", "la", "el", "en", "por", "para", "con", "y"]


def _train_with_stop_words(stop_words, texts, codes):
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=64,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words=stop_words,
                ),
            ),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return pipeline, encoder


def test_the_version_does_not_depend_on_stopword_list_identity(tmp_path):
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]

    pipeline_a, encoder_a = _train_with_stop_words(list(STOPWORDS), texts, codes)
    pipeline_b, encoder_b = _train_with_stop_words(list(STOPWORDS), texts, codes)
    assert (
        pipeline_a.named_steps["tfidf"]._stop_words_id
        != pipeline_b.named_steps["tfidf"]._stop_words_id
    ), "the two stop-word lists must be distinct objects for this test to mean anything"

    common = {
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "raw_samples": ["Ovejas vivas"],
        "metrics": {},
        "training": {},
        "divergence": {},
    }
    first = build_bundle(
        pipeline=pipeline_a, label_encoder=encoder_a, out_root=tmp_path / "a", **common
    )
    second = build_bundle(
        pipeline=pipeline_b, label_encoder=encoder_b, out_root=tmp_path / "b", **common
    )

    assert first.name == second.name


def test_the_version_still_changes_for_a_genuine_change_in_what_the_model_would_answer(tmp_path):
    codes = [c for _, c in CORPUS]
    texts_a = [clean_text(t) for t, _ in CORPUS]
    other_corpus = [
        "gallinas pollos aves de corral vivas",
        "aves vivas para reproduccion",
        "pollitos de un dia de nacidos",
        "fibra sintetica para confeccion textil",
        "tejido sintetico industrial",
        "fibra de poliester para ropa",
    ]
    texts_b = [clean_text(t) for t in other_corpus]

    pipeline_a, encoder_a = _train_with_stop_words(None, texts_a, codes)
    pipeline_b, encoder_b = _train_with_stop_words(None, texts_b, codes)

    common = {
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "raw_samples": ["Ovejas vivas"],
        "metrics": {},
        "training": {},
        "divergence": {},
    }
    first = build_bundle(
        pipeline=pipeline_a, label_encoder=encoder_a, out_root=tmp_path / "a", **common
    )
    second = build_bundle(
        pipeline=pipeline_b, label_encoder=encoder_b, out_root=tmp_path / "b", **common
    )

    assert first.name != second.name


def test_the_parity_rows_carry_the_text_the_cascade_would_hand_the_model(bundle_dir):
    rows = [json.loads(line) for line in (bundle_dir / "parity.jsonl").read_text().splitlines()]

    assert rows
    for row in rows:
        assert row["normalized"] == CONSERVATIVE.apply(row["description"])


def test_a_sample_with_nothing_left_after_cleaning_is_kept_as_a_decline(bundle_dir):
    rows = [json.loads(line) for line in (bundle_dir / "parity.jsonl").read_text().splitlines()]
    blanks = [r for r in rows if r["category"] is None]

    assert blanks, "the whitespace-only sample was dropped instead of recorded"


def test_it_records_the_libraries_that_produced_the_weights(bundle_dir):
    libraries = read_bundle(bundle_dir).manifest.libraries

    assert set(libraries) >= {"scikit-learn", "numpy", "scipy", "joblib", "python"}


def test_it_refuses_a_label_the_taxonomy_does_not_carry(tmp_path, trained):
    pipeline, _ = trained
    encoder = LabelEncoder().fit([1, 999])

    with pytest.raises(ValueError, match="999"):
        build_bundle(
            pipeline=pipeline,
            label_encoder=encoder,
            taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
            raw_samples=["Ovejas vivas"],
            out_root=tmp_path / "m",
            metrics={},
            training={},
            divergence={},
        )


class _ExplodingPipeline:
    def __init__(self, pipeline):
        self._pipeline = pipeline
        self.named_steps = pipeline.named_steps

    def predict_proba(self, texts):
        raise RuntimeError("boom")


def test_a_failure_partway_through_the_build_leaves_no_bundle_directory(tmp_path, trained):
    pipeline, encoder = trained
    exploding = _ExplodingPipeline(pipeline)
    out_root = tmp_path / "models" / "tier1"

    with pytest.raises(RuntimeError, match="boom"):
        build_bundle(
            pipeline=exploding,
            label_encoder=encoder,
            taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
            raw_samples=["Ovejas vivas"],
            out_root=out_root,
            metrics={},
            training={},
            divergence={},
        )

    assert not out_root.exists()


def test_a_second_build_into_the_same_out_root_replaces_the_first(tmp_path, trained):
    pipeline, encoder = trained
    common = {
        "pipeline": pipeline,
        "label_encoder": encoder,
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "metrics": {},
        "training": {},
        "divergence": {},
    }
    out_root = tmp_path / "models" / "tier1"

    first = build_bundle(out_root=out_root, raw_samples=["Ovejas vivas"], **common)
    second = build_bundle(out_root=out_root, raw_samples=["Tela de algodón"], **common)

    assert first == second

    rows = [json.loads(line) for line in (second / "parity.jsonl").read_text().splitlines()]
    assert rows[0]["description"] == "Tela de algodón"
    assert sorted(p.name for p in second.iterdir()) == [
        "manifest.json",
        "parity.jsonl",
        "pipeline.joblib",
    ]


def test_stop_words_string_shortcut_is_counted_not_measured_as_a_string(tmp_path, trained):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    _, encoder = trained
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=64, stop_words="english")),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))

    bundle_dir = build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas"],
        out_root=tmp_path / "models",
        metrics={},
        training={},
        divergence={},
    )

    stop_words = read_bundle(bundle_dir).manifest.hyperparameters["stop_words"]
    assert stop_words == len(ENGLISH_STOP_WORDS)


def _write_procurement_csv(path, descriptions) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\x01")
        writer.writerow(["descripcion_usuario"])
        for description in descriptions:
            writer.writerow([description])


def test_sample_descriptions_always_prefixes_the_fixed_probes(tmp_path):
    from training.tier1.bundle import PARITY_ALWAYS, _sample_descriptions

    path = tmp_path / "corpus.csv"
    _write_procurement_csv(path, [f"item {i}" for i in range(10)])

    sampled = _sample_descriptions(path, count=len(PARITY_ALWAYS) + 5)

    assert sampled[: len(PARITY_ALWAYS)] == list(PARITY_ALWAYS)


def test_sample_descriptions_strides_across_the_sorted_corpus(tmp_path):
    from training.tier1.bundle import PARITY_ALWAYS, _sample_descriptions

    path = tmp_path / "corpus.csv"
    descriptions = [f"item {i:02d}" for i in range(20)]
    _write_procurement_csv(path, descriptions)

    wanted = 5
    sampled = _sample_descriptions(path, count=len(PARITY_ALWAYS) + wanted)
    strided = sampled[len(PARITY_ALWAYS) :]

    ordered = sorted(descriptions)
    stride = len(ordered) // wanted
    assert strided == ordered[::stride][:wanted]
    assert strided != ordered[:wanted]


def test_sample_descriptions_collapses_duplicate_rows(tmp_path):
    from training.tier1.bundle import PARITY_ALWAYS, _sample_descriptions

    path = tmp_path / "corpus.csv"
    _write_procurement_csv(path, ["dup", "dup", "dup", "unique a", "unique b"])

    sampled = _sample_descriptions(path, count=len(PARITY_ALWAYS) + 10)
    strided = sampled[len(PARITY_ALWAYS) :]

    assert strided == sorted({"dup", "unique a", "unique b"})


def test_sample_descriptions_returns_every_distinct_row_when_the_corpus_is_smaller_than_requested(
    tmp_path,
):
    from training.tier1.bundle import PARITY_ALWAYS, _sample_descriptions

    path = tmp_path / "corpus.csv"
    descriptions = ["only one", "only two", "only three"]
    _write_procurement_csv(path, descriptions)

    sampled = _sample_descriptions(path, count=len(PARITY_ALWAYS) + 50)
    strided = sampled[len(PARITY_ALWAYS) :]

    assert strided == sorted(descriptions)


def test_metrics_returns_the_expected_shape(tmp_path, trained):
    import pandas

    from training.tier1.bundle import MIN_TOKENS_FILTER, _metrics

    pipeline, encoder = trained
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    frame = pandas.DataFrame({"text": texts, "label": encoder.transform(codes)})
    test_parquet_path = tmp_path / "test.parquet"
    frame.to_parquet(test_parquet_path)
    train_parquet_path = tmp_path / "train.parquet"
    frame.iloc[:4].to_parquet(train_parquet_path)

    metrics, training = _metrics(
        pipeline,
        train_parquet_path,
        test_parquet_path,
        classes=("animales_vivos", "material_textil"),
    )

    assert set(metrics) == {"accuracy", "f1_weighted", "f1_macro", "coverage_curve"}
    assert training == {
        "rows_trained": 4,
        "rows_tested": len(CORPUS),
        "n_classes": 2,
        "min_tokens_filter": MIN_TOKENS_FILTER,
        "excludes_conflicting_labels": True,
    }
    assert set(metrics["coverage_curve"]) == {
        "0.00",
        "0.30",
        "0.50",
        "0.60",
        "0.70",
        "0.80",
        "0.90",
        "0.95",
    }


def test_metrics_records_no_accuracy_for_a_threshold_nothing_reaches(tmp_path, trained):
    import pandas

    from training.tier1.bundle import _metrics

    pipeline, encoder = trained
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    frame = pandas.DataFrame({"text": texts, "label": encoder.transform(codes)})
    test_parquet_path = tmp_path / "test.parquet"
    frame.to_parquet(test_parquet_path)
    train_parquet_path = tmp_path / "train.parquet"
    frame.to_parquet(train_parquet_path)

    metrics, _ = _metrics(
        pipeline,
        train_parquet_path,
        test_parquet_path,
        classes=("animales_vivos", "material_textil"),
    )

    assert metrics["coverage_curve"]["0.70"]["coverage"] == 0.0
    assert metrics["coverage_curve"]["0.70"]["accuracy"] is None
    assert metrics["coverage_curve"]["0.00"]["coverage"] == 1.0
    assert metrics["coverage_curve"]["0.00"]["accuracy"] is not None


def test_it_refuses_to_build_when_the_notebook_run_recorded_no_fingerprint(tmp_path):
    from training.tier1.bundle import BundleBuildError, _verify_recorded_cleaning_fingerprint

    with pytest.raises(BundleBuildError, match=r"cleaning_fingerprint.txt"):
        _verify_recorded_cleaning_fingerprint(tmp_path)


def test_it_refuses_to_build_when_the_recorded_fingerprint_disagrees(tmp_path):
    from training.tier1.bundle import BundleBuildError, _verify_recorded_cleaning_fingerprint

    (tmp_path / "cleaning_fingerprint.txt").write_text("f" * 64, encoding="utf-8")

    with pytest.raises(BundleBuildError, match="cleaning has changed"):
        _verify_recorded_cleaning_fingerprint(tmp_path)


def test_it_accepts_a_recorded_fingerprint_that_matches(tmp_path):
    from training.tier1.bundle import _verify_recorded_cleaning_fingerprint

    (tmp_path / "cleaning_fingerprint.txt").write_text(behaviour_fingerprint(), encoding="utf-8")

    _verify_recorded_cleaning_fingerprint(tmp_path)


def _main_source(tmp_path, trained, extra):
    import joblib
    import pandas

    pipeline, encoder = trained
    source = tmp_path / "source"
    source.mkdir()
    joblib.dump(pipeline, source / "improved_pipeline_ovr.joblib")
    joblib.dump(encoder, source / "label_encoder.joblib")
    (source / "cleaning_fingerprint.txt").write_text(behaviour_fingerprint(), encoding="utf-8")
    texts = [clean_text(t) for t, _ in CORPUS]
    frame = pandas.DataFrame({"text": texts, "label": encoder.transform([c for _, c in CORPUS])})
    frame.to_parquet(source / "train_deduped.parquet")
    frame.to_parquet(source / "test_deduped.parquet")
    (source / "training_extra.json").write_text(json.dumps(extra), encoding="utf-8")
    samples = tmp_path / "procurement.csv"
    _write_procurement_csv(samples, ["Ovejas vivas"])
    return [
        "--from",
        str(source),
        "--out",
        str(tmp_path / "models"),
        "--samples-from",
        str(samples),
    ]


def _main_manifest(tmp_path, argv):
    from training.tier1 import bundle as bundle_module

    assert bundle_module.main(argv) == 0
    (built,) = (tmp_path / "models").iterdir()
    return read_bundle(built).manifest


def test_main_merges_training_extra_and_zeroes_divergence_for_a_normalized_run(tmp_path, trained):
    argv = _main_source(
        tmp_path,
        trained,
        {"variant": "mixed", "invoice_rows": 3, "normalized_before_cleaning": True},
    )
    manifest = _main_manifest(tmp_path, argv)
    assert manifest.training["variant"] == "mixed" and manifest.training["invoice_rows"] == 3
    assert manifest.divergence["rate"] == 0.0


def test_main_names_the_bundle_after_the_model_training_extra_records(tmp_path, trained):
    manifest = _main_manifest(
        tmp_path, _main_source(tmp_path, trained, {"model": "svc-calibrated"})
    )
    assert manifest.name == "tier1.svc-cal"
    assert manifest.version.startswith("svc-cal-")


def test_main_an_explicit_name_overrides_the_recorded_model(tmp_path, trained):
    argv = [*_main_source(tmp_path, trained, {"model": "svc-calibrated"}), "--name", "tier1.trial"]
    manifest = _main_manifest(tmp_path, argv)
    assert manifest.name == "tier1.trial"
    assert manifest.version.startswith("trial-")


import hashlib
import itertools

import numpy


def _legacy_lr_digest(pipeline) -> str:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    digest = hashlib.sha256()
    for term, index in sorted(vectorizer.vocabulary_.items()):
        digest.update(term.encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(str(index).encode("utf-8"))
        digest.update(b"\x1e")
    digest.update(vectorizer.idf_.tobytes())
    digest.update(b"\x1e")
    for estimator in classifier.estimators_:
        digest.update(estimator.coef_.tobytes())
        digest.update(b"\x1e")
        digest.update(estimator.intercept_.tobytes())
        digest.update(b"\x1e")
    digest.update(numpy.asarray(classifier.classes_).tobytes())
    return digest.hexdigest()


def test_the_lr_digest_is_unchanged_by_the_generalisation(trained):
    from training.tier1.bundle import _model_digest

    pipeline, _ = trained
    assert _model_digest(pipeline) == _legacy_lr_digest(pipeline)


SVC_CORPUS = [
    *CORPUS,
    ("vacas lecheras en pie", 1),
    ("chivos vivos de cria", 1),
    ("gallinas ponedoras vivas", 1),
    ("tela estampada de algodon", 5),
    ("hilo de lino crudo", 5),
    ("tela cruda por metro", 5),
]


@pytest.fixture(scope="module")
def trained_svc():
    from training.tier1.train import build_classifier, build_vectorizer

    texts = [clean_text(t) for t, _ in SVC_CORPUS]
    codes = [c for _, c in SVC_CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", build_vectorizer("word-char", None)),
            ("clf", build_classifier("svc-calibrated")),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return pipeline, encoder


def _build(tmp_path, pipeline, encoder, name="tier1.svc-cal"):
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas", "Tela de algodón", "  ", "Folders\xa0verde"],
        out_root=tmp_path / "models" / "tier1",
        metrics={"accuracy": 1.0},
        training={"rows_trained": len(SVC_CORPUS)},
        divergence={"rate": 0.0},
        name=name,
    )


def test_a_calibrated_svc_bundle_loads_and_passes_parity(tmp_path, trained_svc):
    from einvoice.normalize import CONSERVATIVE
    from einvoice.tier1 import load_tier1

    pipeline, encoder = trained_svc
    root = _build(tmp_path, pipeline, encoder)
    manifest = read_bundle(root).manifest

    assert manifest.version.startswith("svc-cal-")
    assert manifest.hyperparameters["vectorizer"] == "FeatureUnion"
    assert set(manifest.hyperparameters["parts"]) == {"word", "char"}
    assert manifest.hyperparameters["parts"]["char"]["analyzer"] == "char_wb"
    classifier = load_tier1(root, taxonomy_version="v1", normalization=CONSERVATIVE)
    [answer] = classifier.classify_batch([("ovejas vivas", {})])
    assert answer[0].category == "animales_vivos"


def test_the_digest_covers_the_calibrators(trained_svc):
    import copy

    from training.tier1.bundle import _model_digest

    pipeline, _ = trained_svc
    altered = copy.deepcopy(pipeline)
    calibrator = altered.named_steps["clf"].calibrated_classifiers_[0].calibrators[0]
    calibrator.a_ = calibrator.a_ + 0.5

    assert _model_digest(altered) != _model_digest(pipeline)


def test_the_digest_covers_the_character_vocabulary(trained_svc):
    import copy

    from training.tier1.bundle import _model_digest

    pipeline, _ = trained_svc
    altered = copy.deepcopy(pipeline)
    char = dict(altered.named_steps["tfidf"].transformer_list)["char"]
    char.idf_ = char.idf_ * 1.01

    assert _model_digest(altered) != _model_digest(pipeline)


def test_n_jobs_does_not_change_the_version(tmp_path, trained_svc):
    import copy

    pipeline, encoder = trained_svc
    parallel = copy.deepcopy(pipeline)
    parallel.named_steps["clf"].set_params(estimator__n_jobs=8)
    serial = copy.deepcopy(pipeline)
    serial.named_steps["clf"].set_params(estimator__n_jobs=None)

    first = read_bundle(_build(tmp_path / "a", parallel, encoder)).manifest
    second = read_bundle(_build(tmp_path / "b", serial, encoder)).manifest

    assert first.version == second.version
    assert "n_jobs" not in first.hyperparameters["classifier"]


LR_MANIFEST_CLASSIFIER = (
    "OneVsRestClassifier(estimator=LogisticRegression(max_iter=1000,\n"
    "                                                 solver='liblinear'))"
)


def test_the_lr_classifier_renders_as_the_committed_manifest_records_it():
    from training.tier1.bundle import _classifier_repr
    from training.tier1.train import build_classifier

    classifier = build_classifier("lr-ovr")
    assert _classifier_repr(classifier) == LR_MANIFEST_CLASSIFIER == repr(classifier)


def _canonical_bundle(tmp_path, trained, **overrides):
    from einvoice.normalize import CANONICAL

    pipeline, encoder = trained
    kwargs = {
        "pipeline": pipeline,
        "label_encoder": encoder,
        "taxonomy": load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        "raw_samples": ["Ovejas vivas", "Tela de algodón 2MTS"],
        "out_root": tmp_path / "models",
        "metrics": {},
        "training": {},
        "divergence": {},
        "normalization": CANONICAL,
    }
    kwargs.update(overrides)
    return build_bundle(**kwargs)


def test_a_canonical_bundle_records_its_normalization_and_builds_parity_through_it(
    tmp_path, trained
):
    from einvoice.normalize import CANONICAL
    from training.tier1.bundle import CANONICAL_PARITY_PROBES

    root = _canonical_bundle(tmp_path, trained)
    manifest = read_bundle(root).manifest
    rows = [json.loads(line) for line in (root / "parity.jsonl").read_text().splitlines()]

    assert manifest.input_normalization == "canonical-v1"
    assert manifest.normalization_fingerprint == normalization_behaviour_fingerprint(CANONICAL)
    assert [r["description"] for r in rows] == [
        "Ovejas vivas",
        "Tela de algodón 2MTS",
        *CANONICAL_PARITY_PROBES,
    ]
    for row in rows:
        assert row["normalized"] == CANONICAL.apply(row["description"])


def test_the_canonical_parity_probes_cover_a_vehicle_mojibake_and_a_fused_unit():
    from preprocessor.canonical import classify_family
    from training.tier1.bundle import CANONICAL_PARITY_PROBES

    families = {classify_family(p) for p in CANONICAL_PARITY_PROBES}
    assert "vehiculo_referencia" in families
    assert any("¿" in p for p in CANONICAL_PARITY_PROBES)
    assert any(
        c.isdigit() and n.isalpha()
        for p in CANONICAL_PARITY_PROBES
        for c, n in itertools.pairwise(p)
    )


def test_a_conservative_bundle_carries_no_canonical_probes(bundle_dir):
    rows = [json.loads(line) for line in (bundle_dir / "parity.jsonl").read_text().splitlines()]
    assert [r["description"] for r in rows] == [
        "Ovejas vivas",
        "Tela de algodón",
        "  ",
        "Folders\xa0verde",
    ]


def test_a_canonical_bundle_loads_under_the_canonical_form_and_is_refused_under_conservative(
    tmp_path, trained
):
    from einvoice.bundles import BundleError
    from einvoice.normalize import CANONICAL
    from einvoice.tier1 import load_tier1

    root = _canonical_bundle(tmp_path, trained)

    classifier = load_tier1(root, taxonomy_version="v1", normalization=CANONICAL)
    assert classifier.input_normalization == "canonical-v1"
    with pytest.raises(
        BundleError,
        match=(
            "this bundle was fitted under normalization 'canonical-v1', "
            "and the run normalizes with 'conservative'"
        ),
    ):
        load_tier1(root, taxonomy_version="v1", normalization=CONSERVATIVE)


def test_the_same_weights_under_another_normalization_are_another_version(
    tmp_path, trained, bundle_dir
):
    root = _canonical_bundle(tmp_path, trained)
    assert read_bundle(root).manifest.version != read_bundle(bundle_dir).manifest.version


def test_main_takes_the_normalization_training_extra_records(tmp_path, trained):
    from einvoice.normalize import CANONICAL
    from einvoice.tier1 import load_tier1

    argv = _main_source(
        tmp_path,
        trained,
        {"normalized_before_cleaning": True, "input_normalization": "canonical-v1"},
    )
    manifest = _main_manifest(tmp_path, argv)

    assert manifest.input_normalization == "canonical-v1"
    assert manifest.divergence["note"] == (
        "trained on clean_text(canonical-v1(raw)), the text the cascade hands the model"
    )
    (built,) = (tmp_path / "models").iterdir()
    load_tier1(built, normalization=CANONICAL)


def test_main_reads_a_training_output_with_no_recorded_normalization_as_conservative(
    tmp_path, trained
):
    argv = _main_source(tmp_path, trained, {"normalized_before_cleaning": True})
    manifest = _main_manifest(tmp_path, argv)

    assert manifest.input_normalization == "conservative"
    assert manifest.normalization_fingerprint == normalization_behaviour_fingerprint(CONSERVATIVE)
    assert manifest.divergence["note"] == (
        "trained on clean_text(conservative(raw)), the text the cascade hands the model"
    )


def test_main_refuses_a_normalization_it_does_not_know(tmp_path, trained):
    from training.tier1 import bundle as bundle_module

    argv = _main_source(tmp_path, trained, {"input_normalization": "canonical-v9"})
    with pytest.raises(ValueError, match="unknown normalization 'canonical-v9'"):
        bundle_module.main(argv)
