import csv
import json

import pytest

pytest.importorskip("sklearn")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from einvoice.normalize import CONSERVATIVE
from einvoice.tier1 import load_tier1
from preprocessor.tier1_cleaning import clean_text
from taxonomy.schema import load_taxonomy
from training.tier1.bundle import build_bundle
from training.tier1.score_corpus import main, read_lines, score_rows

CORPUS = [
    ("cerdos ovejas ganado vacuno vivo", 1),
    ("ovejas vivas de granja", 1),
    ("ganado vacuno vivo en pie", 1),
    ("hilo de algodon tela de lino", 5),
    ("tela de algodon por metro", 5),
    ("hilo de poliester industrial", 5),
]


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas", "Tela de algodón"],
        out_root=tmp_path_factory.mktemp("b"),
        metrics={},
        training={},
        divergence={},
    )


def test_read_lines_splits_only_on_crlf(tmp_path):
    path = tmp_path / "items.csv"
    path.write_bytes('﻿TOPAZ T35, "YELLOW"\r\nA\rB\nC  \r\n12345\r\n\r\nlast'.encode())

    assert read_lines(path) == ['TOPAZ T35, "YELLOW"', "A\rB\nC  ", "12345", "", "last"]


def test_score_rows_short_circuits_numbers_and_declines_empty_cleaning(bundle_dir):
    classifier = load_tier1(bundle_dir)
    rows = score_rows(classifier, ["30012345", "   ", "жΩ", "Ovejas vivas"], tau1=0.0)

    assert [r["reason"] for r in rows] == [
        "numeric_short_circuit",
        "numeric_short_circuit",
        "tier1_declined",
        "answered",
    ]
    assert rows[0]["top_category"] is None and rows[0]["admitted"] is False
    assert rows[2]["top_category"] is None and rows[2]["preprocessed_text"] == ""
    assert rows[3]["top_category"] == "animales_vivos" and rows[3]["admitted"] is True


def test_score_rows_matches_the_classifier_row_for_row(bundle_dir):
    classifier = load_tier1(bundle_dir)
    descriptions = ["Ovejas vivas", "TELA  de Algodón", "Folders\xa0verde", "hilo industrial"]
    rows = score_rows(classifier, descriptions, tau1=0.7)

    expected = classifier.classify_batch([(CONSERVATIVE.apply(d), {}) for d in descriptions])
    for row, answer, description in zip(rows, expected, descriptions):
        assert row["top_category"] == answer[0].category
        assert row["top_confidence"] == answer[0].confidence
        assert row["admitted"] is (answer[0].confidence >= 0.7)
        assert row["preprocessed_text"] == clean_text(CONSERVATIVE.apply(description))


@pytest.fixture(scope="module")
def confident_bundle_dir(tmp_path_factory):
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear", C=100.0))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas"],
        out_root=tmp_path_factory.mktemp("confident"),
        metrics={},
        training={},
        divergence={},
    )


SERVICE_DESCRIPTIONS = [
    "30012345",
    "1.234,50",
    "   ",
    "",
    "жΩ",
    "OVEJAS  vivas de granja",
    "Tela de algodón por metro",
    "Folders\xa0verde",
    "hilo",
    "ganado",
]


def _service_results(
    bundle, descriptions, normalization=CONSERVATIVE, intake_rules=None, **thresholds
):
    from einvoice.cache import InMemoryCache
    from einvoice.cascade import CacheMode, build_item_classifier
    from einvoice.tiers import default_tiers
    from einvoice.types import Item

    service = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        normalization=normalization,
        cache_mode=CacheMode.OFF,
        intake_rules=intake_rules,
        tiers=default_tiers(load_tier1(bundle), None, None),
        **thresholds,
    )
    return list(
        service.classify_many(
            Item(invoice_id="x", line_no=i, description=d) for i, d in enumerate(descriptions)
        )
    )


def _assert_rows_match_the_service(rows, results):
    from einvoice.types import ItemState

    for row, result in zip(rows, results, strict=True):
        where = result.item.description
        if result.final_source == "intake_rule":
            assert row["reason"] == "intake_template", where
            assert row["top_category"] is None and row["admitted"] is False, where
            continue
        if result.state == ItemState.UNCLASSIFIABLE_NUMERIC:
            assert row["reason"] == "numeric_short_circuit", where
            assert row["top_category"] is None and row["admitted"] is False, where
            continue
        top = result.tier_predictions["tier1"]
        if not top:
            assert row["reason"] == "tier1_declined", where
            assert row["top_category"] is None and row["admitted"] is False, where
            continue
        assert (row["top_category"], row["top_confidence"]) == (
            top[0].category,
            top[0].confidence,
        ), where
        assert row["admitted"] is (result.state == ItemState.DONE), where
        if row["admitted"]:
            assert (result.final_category, result.final_source) == (row["top_category"], "tier1"), (
                where
            )


def test_score_rows_answers_as_the_service_does_under_the_policy_it_reads(confident_bundle_dir):
    from thresholds.schema import load_policy
    from training.tier1.score_corpus import unknown_value_band

    policy = load_policy("profiles/example/thresholds/v1.yaml")
    results = _service_results(confident_bundle_dir, SERVICE_DESCRIPTIONS, policy=policy)
    rows = score_rows(
        load_tier1(confident_bundle_dir), SERVICE_DESCRIPTIONS, unknown_value_band(policy).tau1
    )

    _assert_rows_match_the_service(rows, results)
    assert {r["reason"] for r in rows} == {"numeric_short_circuit", "tier1_declined", "answered"}
    assert {r["admitted"] for r in rows if r["reason"] == "answered"} == {True, False}


def test_score_rows_admits_a_confidence_exactly_at_tau1_as_the_service_does(confident_bundle_dir):
    from thresholds.schema import Thresholds

    classifier = load_tier1(confident_bundle_dir)
    [answer] = classifier.classify_batch([(CONSERVATIVE.apply("hilo"), {})])
    tau1 = answer[0].confidence
    at_tau = Thresholds(tau1=tau1, tau2=1.0, tau3=1.0, band_id="edge", policy_version="test")
    results = _service_results(
        confident_bundle_dir, ["hilo"], resolve_thresholds=lambda item: at_tau
    )
    rows = score_rows(classifier, ["hilo"], tau1)

    _assert_rows_match_the_service(rows, results)
    assert rows[0]["admitted"] is True


def test_main_writes_the_four_files_in_the_lr_runs_shape(bundle_dir, tmp_path):
    source = tmp_path / "items.csv"
    lines = ["Ovejas vivas de granja", "12345", "Tela de algodón, por metro", "", "hilo"] * 3
    source.write_bytes(("﻿" + "\r\n".join(lines) + "\r\n").encode("utf-8"))
    out = tmp_path / "out"

    assert (
        main(
            [
                "--input",
                str(source),
                "--bundle",
                str(bundle_dir),
                "--out",
                str(out),
                "--workers",
                "2",
                "--chunk",
                "4",
                "--sample",
                "5",
            ]
        )
        == 0
    )

    with open(out / "items-scored.csv", encoding="utf-8", newline="") as handle:
        scored = list(csv.DictReader(handle))
    assert list(scored[0]) == [
        "row_id",
        "description",
        "preprocessed_text",
        "top_category",
        "top_confidence",
        "threshold_band_id",
        "admitted",
        "final_category",
    ]
    assert [int(r["row_id"]) for r in scored] == list(range(len(lines)))
    assert [r["description"] for r in scored] == lines
    assert all(r["threshold_band_id"] == "standard" for r in scored)
    assert all(
        (r["final_category"] == r["top_category"]) == (r["admitted"] == "1")
        or r["top_category"] == ""
        for r in scored
    )

    stats = json.loads((out / "stats-items.json").read_text())
    assert stats["rows"] == len(lines)
    assert stats["rows_without_a_prediction"] == {"numeric_short_circuit": 6, "tier1_declined": 0}
    assert stats["tau1"] == 0.7 and stats["threshold_band"] == "standard"
    assert list(stats["coverage_curve"]) == [
        "0.00",
        "0.30",
        "0.50",
        "0.60",
        "0.70",
        "0.80",
        "0.90",
        "0.95",
    ]
    assert stats["coverage_curve"]["0.00"]["rows"] == len(lines)

    analysis = json.loads((out / "analysis-items.json").read_text())
    assert [b["bucket"] for b in analysis["by_token_count"]] == [
        "0 (no answer)",
        "1 token",
        "2 tokens",
        "3-4 tokens",
        "5-7 tokens",
        "8+ tokens",
    ]
    assert sum(b["rows"] for b in analysis["by_token_count"]) == len(lines)

    sample = [json.loads(l) for l in (out / "sample.jsonl").read_text().splitlines()]
    assert len(sample) == 5
    assert [s["line_no"] for s in sample] == sorted(s["line_no"] for s in sample)
    assert all(
        s["invoice_id"] == f"items-{s['line_no']:09d}" and s["description"] == lines[s["line_no"]]
        for s in sample
    )


def test_the_coverage_curve_at_tau1_counts_exactly_the_admitted_rows():
    import numpy

    from training.tier1.score_corpus import _Accumulator, _stats

    tau1 = 0.7
    confidences = [numpy.nextafter(tau1, 0.0), tau1, 0.9, 0.2]
    acc = _Accumulator(tau1)
    acc.add(
        [
            {
                "description": str(c),
                "preprocessed_text": "tela",
                "top_category": "material_textil",
                "top_confidence": float(c),
                "admitted": c >= tau1,
                "reason": "answered",
            }
            for c in confidences
        ]
    )

    stats = _stats(acc, "items.csv", "bundle", "standard", 0.0)
    assert stats["coverage_curve"]["0.70"]["rows"] == stats["admitted"] == 2


TEMPLATE = "Cargo por servicio mensual 000009370012345 Fecha:2026/03/11"


@pytest.fixture(scope="module")
def canonical_bundle_dir(tmp_path_factory):
    from einvoice.normalize import CANONICAL

    texts = [clean_text(CANONICAL.apply(t)) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear", C=100.0))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas"],
        out_root=tmp_path_factory.mktemp("canonical"),
        metrics={},
        training={},
        divergence={},
        normalization=CANONICAL,
    )


CANONICAL_DESCRIPTIONS = [*SERVICE_DESCRIPTIONS, TEMPLATE, "Tela de algodón 2MTS", "12 x 3"]


def test_score_rows_normalizes_with_the_bundles_own_normalization(canonical_bundle_dir):
    from einvoice.normalize import CANONICAL

    classifier = load_tier1(canonical_bundle_dir)
    rows = score_rows(classifier, ["Tela de algodón 2MTS", "OVEJAS  vivas"], tau1=0.0)

    expected = classifier.classify_batch(
        [(CANONICAL.apply(d), {}) for d in ["Tela de algodón 2MTS", "OVEJAS  vivas"]]
    )
    assert [r["preprocessed_text"] for r in rows] == ["tela de algodon mt", "ovejas vivas"]
    assert [(r["top_category"], r["top_confidence"]) for r in rows] == [
        (a[0].category, a[0].confidence) for a in expected
    ]


def test_score_rows_reports_a_template_row_apart_under_the_canonical_form(
    canonical_bundle_dir, confident_bundle_dir
):
    rows = score_rows(load_tier1(canonical_bundle_dir), [TEMPLATE], tau1=0.0)
    assert rows[0]["reason"] == "intake_template"
    assert rows[0]["top_category"] is None and rows[0]["admitted"] is False

    rows = score_rows(load_tier1(confident_bundle_dir), [TEMPLATE], tau1=0.0)
    assert rows[0]["reason"] == "answered"


def test_score_rows_answers_as_the_canonical_service_with_intake_rules_does(canonical_bundle_dir):
    from einvoice.intake import load_intake_rules, pack_intake_rules
    from einvoice.normalize import CANONICAL
    from thresholds.schema import load_policy
    from training.tier1.score_corpus import unknown_value_band

    policy = load_policy("profiles/example/thresholds/v1.yaml")
    rules = load_intake_rules(
        pack_intake_rules(), taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml")
    )
    results = _service_results(
        canonical_bundle_dir,
        CANONICAL_DESCRIPTIONS,
        normalization=CANONICAL,
        intake_rules=rules,
        policy=policy,
    )
    rows = score_rows(
        load_tier1(canonical_bundle_dir), CANONICAL_DESCRIPTIONS, unknown_value_band(policy).tau1
    )

    _assert_rows_match_the_service(rows, results)
    assert {r["reason"] for r in rows} == {"numeric_short_circuit", "intake_template", "answered"}


def test_main_scores_a_canonical_bundle_and_counts_template_rows(canonical_bundle_dir, tmp_path):
    source = tmp_path / "items.csv"
    lines = ["Ovejas vivas de granja", "12345", TEMPLATE, "Tela de algodón 2MTS"]
    source.write_bytes(("\ufeff" + "\r\n".join(lines) + "\r\n").encode("utf-8"))
    out = tmp_path / "out"

    assert (
        main(
            [
                "--input",
                str(source),
                "--bundle",
                str(canonical_bundle_dir),
                "--out",
                str(out),
                "--workers",
                "1",
                "--sample",
                "2",
            ]
        )
        == 0
    )

    stats = json.loads((out / "stats-items.json").read_text())
    assert stats["rows_without_a_prediction"] == {
        "numeric_short_circuit": 1,
        "tier1_declined": 0,
        "intake_template": 1,
    }
    assert stats["input_normalization"] == "canonical-v1"
