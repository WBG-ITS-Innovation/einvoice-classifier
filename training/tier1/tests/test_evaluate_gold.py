import json

import numpy
import pytest

pytest.importorskip("sklearn")

from training.tier1.evaluate_gold import coverage_at_precision, evaluate_bundle, main, read_gold
from training.tier1.tests.test_bundle import bundle_dir, trained  # noqa: F401  (fixtures)


def test_read_gold_keeps_every_row_with_its_reason(tmp_path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        json.dumps(
            {
                "key": "a",
                "description": "Ovejas Vivas",
                "category": "animales_vivos",
                "source": "hitl_review",
            }
        )
        + "\n"
        + json.dumps(
            {
                "key": "b",
                "description": "Ovejas Vivas Raras",
                "category": None,
                "source": "hitl_review",
                "reason": "not_goods_or_services",
            }
        )
        + "\n"
        + json.dumps(
            {
                "key": "c",
                "description": "VIATICOS A CARLOS M",
                "category": "servicios",
                "source": "hitl_review",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = read_gold(gold)
    assert rows == [
        {"key": "a", "description": "Ovejas Vivas", "category": "animales_vivos", "reason": None},
        {
            "key": "b",
            "description": "Ovejas Vivas Raras",
            "category": None,
            "reason": "not_goods_or_services",
        },
        {
            "key": "c",
            "description": "VIATICOS A CARLOS M",
            "category": "servicios",
            "reason": None,
        },
    ]


def test_read_gold_refuses_a_row_that_is_not_hitl_review(tmp_path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        json.dumps(
            {"key": "a", "description": "x", "category": "animales_vivos", "source": "llm_label"}
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="llm_label"):
        read_gold(gold)


def test_coverage_at_precision_finds_the_widest_threshold_meeting_the_target():
    y_true = numpy.array(["a", "a", "a", "b"])
    y_pred = numpy.array(["a", "a", "b", "b"])
    confidence = numpy.array([0.9, 0.8, 0.7, 0.6])
    coverage, threshold = coverage_at_precision(y_true, y_pred, confidence, 0.75)
    assert coverage == 1.0 and threshold == pytest.approx(0.6, abs=0.011)
    coverage, threshold = coverage_at_precision(y_true, y_pred, confidence, 0.99)
    assert coverage == 0.5 and threshold == pytest.approx(0.8, abs=0.011)


def test_coverage_at_precision_reports_zero_when_no_threshold_meets_it():
    assert coverage_at_precision(
        numpy.array(["a"]), numpy.array(["b"]), numpy.array([0.9]), 0.5
    ) == (0.0, None)


def test_evaluate_bundle_reports_the_headline_fields(bundle_dir, tmp_path):
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy

    rows = [
        {"key": "1", "description": "ovejas vivas de granja", "category": "animales_vivos"},
        {"key": "2", "description": "tela de algodon por metro", "category": "material_textil"},
    ]
    report = evaluate_bundle(
        bundle_dir,
        rows,
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        reference_precision=None,
    )
    for field in (
        "version",
        "evaluated",
        "accuracy",
        "brier",
        "ece",
        "curve",
        "operating_points",
        "coverage_at_precision",
        "per_category",
    ):
        assert field in report, field
    assert set(report["coverage_at_precision"]) == {"0.85", "0.90"}
    assert report["per_category"]["animales_vivos"]["support"] == 1


def test_evaluate_bundle_does_not_count_a_declined_row_as_covered_at_threshold_zero(bundle_dir):
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy

    rows = [
        {"key": str(i), "description": "ovejas vivas de granja", "category": "animales_vivos"}
        for i in range(9)
    ] + [
        {"key": "decline", "description": "привет", "category": "material_textil"},
    ]
    report = evaluate_bundle(
        bundle_dir,
        rows,
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        reference_precision=None,
    )

    assert report["coverage_at_precision"]["0.85"]["coverage"] == pytest.approx(0.9)
    assert report["coverage_at_precision"]["0.90"]["coverage"] == pytest.approx(0.9)
    assert report["answered"] == 9


def test_main_refuses_a_reference_bundle_whose_standard_band_has_zero_coverage(
    bundle_dir, tmp_path
):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        json.dumps(
            {
                "key": "1",
                "description": "ovejas vivas de granja",
                "category": "animales_vivos",
                "source": "hitl_review",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zero coverage"):
        main(
            [
                "--bundle",
                str(bundle_dir),
                "--gold",
                str(gold),
                "--reference-bundle",
                str(bundle_dir),
                "--json",
                str(tmp_path / "report.json"),
            ]
        )


def test_evaluate_bundle_refuses_a_gold_set_that_is_entirely_out_of_scope(bundle_dir):
    from einvoice.tier_evaluate import EvaluationError
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy

    with pytest.raises(EvaluationError, match="empty"):
        evaluate_bundle(
            bundle_dir,
            [],
            policy=load_policy("profiles/example/thresholds/v1.yaml"),
            taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
            reference_precision=None,
        )


from training.tier1.evaluate_gold import weighted_coverage_at_precision, weights_for


def _allocation(available, quota):
    return {
        "sizes": {
            "4": {"strata": {s: {"available": available[s], "quota": quota[s]} for s in available}}
        }
    }


def test_weights_are_inverse_inclusion_probabilities():
    rows = [{"key": "a"}, {"key": "b"}]
    weights = weights_for(
        rows, _allocation({"x": 100, "y": 10}, {"x": 2, "y": 2}), 4, {"a": "x", "b": "y"}
    )
    assert list(weights) == [50.0, 5.0]


def test_weights_refuse_a_gold_key_without_a_stratum():
    with pytest.raises(ValueError, match="gold key 'b' has no stratum"):
        weights_for([{"key": "b"}], _allocation({"x": 1}, {"x": 1}), 4, {})


def test_weights_refuse_a_size_the_allocation_does_not_hold():
    with pytest.raises(ValueError, match="allocation has no draw of size 9"):
        weights_for([{"key": "a"}], _allocation({"x": 1}, {"x": 1}), 9, {"a": "x"})


def test_weights_refuse_a_uniform_draw_report():
    report = {"mode": "uniform", "sizes": {"4": {"keys": 4, "groups": 4}}}
    with pytest.raises(ValueError, match="a uniform draw's report, not an allocation"):
        weights_for([{"key": "a"}], report, 4, {"a": "x"})


def test_weights_refuse_more_gold_rows_than_the_draw_held():
    rows = [{"key": k} for k in "abcde"]
    with pytest.raises(ValueError, match="gold has 5 rows but the allocation's draw of 4 held 4"):
        weights_for(rows, _allocation({"x": 100}, {"x": 4}), 4, dict.fromkeys("abcde", "x"))


def test_weights_refuse_more_gold_rows_in_a_stratum_than_its_quota():
    rows = [{"key": "a"}, {"key": "b"}, {"key": "c"}]
    with pytest.raises(
        ValueError, match="gold has 2 rows in stratum 'y', more than the allocation's quota of 1"
    ):
        weights_for(
            rows,
            _allocation({"x": 100, "y": 10}, {"x": 3, "y": 1}),
            4,
            {"a": "y", "b": "y", "c": "x"},
        )


def test_evaluate_gold_reports_a_refused_allocation_as_a_command_error(tmp_path):
    (tmp_path / "gold.jsonl").write_text(
        json.dumps(
            {"key": "a", "description": "A", "category": "alimentos", "source": "hitl_review"}
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "gold-draw.json").write_text(
        json.dumps({"mode": "uniform", "sizes": {"2000": {"keys": 2000, "groups": 2000}}}),
        encoding="utf-8",
    )
    (tmp_path / "strata.jsonl").write_text(
        json.dumps({"key": "a", "stratum": "alimentos"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="a uniform draw's report, not an allocation"):
        main(
            [
                "--bundle",
                str(tmp_path / "no-bundle"),
                "--gold",
                str(tmp_path / "gold.jsonl"),
                "--allocation",
                str(tmp_path / "gold-draw.json"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--json",
                str(tmp_path / "out.json"),
            ]
        )


def test_weighted_coverage_matches_unweighted_at_equal_weights_and_moves_with_weight():
    y_true = numpy.asarray(["a", "a", "b", "b"])
    y_pred = numpy.asarray(["a", "b", "b", "b"])
    confidence = numpy.asarray([0.9, 0.9, 0.9, 0.2])
    assert weighted_coverage_at_precision(y_true, y_pred, confidence, numpy.ones(4), 0.6) == (
        1.0,
        0.2,
    )
    heavy_wrong = weighted_coverage_at_precision(
        y_true, y_pred, confidence, numpy.asarray([1, 10, 1, 1.0]), 0.6
    )
    assert heavy_wrong == (0.0, None)


def _canonical_bundle(tmp_path, trained):
    from einvoice.normalize import CANONICAL
    from taxonomy.schema import load_taxonomy
    from training.tier1.bundle import build_bundle

    pipeline, encoder = trained
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas"],
        out_root=tmp_path / "canonical",
        metrics={},
        training={},
        divergence={},
        normalization=CANONICAL,
    )


GOLD_DESCRIPTIONS = ["Tela de algodón 2MTS", "Ovejas vivas del 07 al 14 de granja"]


def test_evaluate_bundle_normalizes_gold_with_the_bundles_own_normalization(
    tmp_path, trained, bundle_dir
):
    from einvoice.normalize import CANONICAL, CONSERVATIVE
    from einvoice.tier1 import load_tier1
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy

    rows = [
        {"key": str(i), "description": d, "category": "material_textil"}
        for i, d in enumerate(GOLD_DESCRIPTIONS)
    ]
    for root, normalization in (
        (_canonical_bundle(tmp_path, trained), CANONICAL),
        (bundle_dir, CONSERVATIVE),
    ):
        report = evaluate_bundle(
            root,
            rows,
            policy=load_policy("profiles/example/thresholds/v1.yaml"),
            taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
            reference_precision=None,
        )
        expected = load_tier1(root).classify_batch(
            [(normalization.apply(d), {}) for d in GOLD_DESCRIPTIONS]
        )
        assert [(r["predicted"], r["confidence"]) for r in report["rows"]] == [
            (a[0].category, a[0].confidence) for a in expected
        ]


def test_main_loads_a_canonical_bundle_under_its_own_normalization(tmp_path, trained):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        "".join(
            json.dumps(
                {
                    "key": str(i),
                    "description": d,
                    "category": "animales_vivos",
                    "source": "hitl_review",
                }
            )
            + "\n"
            for i, d in enumerate(["ovejas vivas de granja"] * 3 + GOLD_DESCRIPTIONS)
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"

    assert (
        main(
            [
                "--bundle",
                str(_canonical_bundle(tmp_path, trained)),
                "--gold",
                str(gold),
                "--json",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["evaluated"] == 5


def _consensus_file(path, descriptions, source="llm_consensus"):
    path.write_text(
        "".join(
            json.dumps(
                {"key": str(i), "description": d, "category": "animales_vivos", "source": source}
            )
            + "\n"
            for i, d in enumerate(descriptions)
        ),
        encoding="utf-8",
    )
    return path


def test_a_provisional_file_is_refused_without_the_flag_naming_it(tmp_path):
    gold = _consensus_file(tmp_path / "consensus.jsonl", ["ovejas vivas"])
    with pytest.raises(ValueError, match="--provisional"):
        read_gold(gold)


def test_the_flag_accepts_consensus_rows_and_refuses_hand_reviewed_ones(tmp_path):
    rows = read_gold(
        _consensus_file(tmp_path / "consensus.jsonl", ["ovejas vivas"]), provisional=True
    )
    assert rows == [
        {"key": "0", "description": "ovejas vivas", "category": "animales_vivos", "reason": None}
    ]
    with pytest.raises(ValueError, match="hitl_review"):
        read_gold(
            _consensus_file(tmp_path / "gold.jsonl", ["ovejas vivas"], source="hitl_review"),
            provisional=True,
        )


def test_the_report_names_its_gold_source(tmp_path, trained, capsys):
    out = tmp_path / "report.json"
    gold = _consensus_file(
        tmp_path / "consensus.jsonl", ["ovejas vivas de granja"] * 3 + GOLD_DESCRIPTIONS
    )
    assert (
        main(
            [
                "--bundle",
                str(_canonical_bundle(tmp_path, trained)),
                "--gold",
                str(gold),
                "--provisional",
                "--json",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert report["provisional"] is True and report["gold_source"] == "llm_consensus"
    assert "answered before tier 1 " in capsys.readouterr().out
    hand = tmp_path / "hand.json"
    gold = _consensus_file(
        tmp_path / "gold.jsonl", ["ovejas vivas de granja"] * 3 + GOLD_DESCRIPTIONS, "hitl_review"
    )
    main(
        [
            "--bundle",
            str(_canonical_bundle(tmp_path / "b", trained)),
            "--gold",
            str(gold),
            "--json",
            str(hand),
        ]
    )
    assert json.loads(hand.read_text())["provisional"] is False


class _Scripted:
    version = "scripted"

    def __init__(self, answers):
        self.answers = answers

    def classify_batch(self, items):
        from einvoice.types import Prediction

        return [
            [Prediction(category=self.answers[text][0], confidence=self.answers[text][1])]
            for text, _ in items
        ]


def _evaluate_scripted(monkeypatch, bundle_dir, rows, answers):
    from einvoice.normalize import CONSERVATIVE
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy
    from training.tier1 import evaluate_gold

    scripted = {CONSERVATIVE.apply(text): answer for text, answer in answers.items()}
    monkeypatch.setattr(evaluate_gold, "load_tier1", lambda *a, **k: _Scripted(scripted))
    return evaluate_bundle(
        bundle_dir,
        rows,
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        reference_precision=None,
    )


def _row(key, description, category, reason=None):
    return {"key": key, "description": description, "category": category, "reason": reason}


IN_SCOPE = _row("k", "ovejas vivas de granja", "animales_vivos")


def test_out_of_scope_gold_rows_are_reported_per_reason_not_dropped(monkeypatch, bundle_dir):
    rows = [
        IN_SCOPE,
        _row("a", "falta de datos aqui", None, "insufficient_information"),
        _row("b", "gastos varios del mes", None, "not_goods_or_services"),
    ]
    report = _evaluate_scripted(
        monkeypatch,
        bundle_dir,
        rows,
        {
            "ovejas vivas de granja": ("animales_vivos", 0.95),
            "falta de datos aqui": ("animales_vivos", 0.99),
            "gastos varios del mes": ("animales_vivos", 0.10),
        },
    )
    assert report["out_of_scope"]["insufficient_information"] == {
        "rows": 1,
        "accepted_at_standard_tau1": 1,
    }
    assert report["out_of_scope"]["not_goods_or_services"] == {
        "rows": 1,
        "accepted_at_standard_tau1": 0,
    }
    assert report["out_of_scope"]["unknown"] == {"rows": 0, "accepted_at_standard_tau1": 0}
    assert report["evaluated"] == 1 and [r["key"] for r in report["rows"]] == ["k"]


def test_a_null_row_with_no_reason_is_reported_as_unknown(monkeypatch, bundle_dir):
    report = _evaluate_scripted(
        monkeypatch,
        bundle_dir,
        [IN_SCOPE, _row("a", "algo sin razon", None)],
        {
            "ovejas vivas de granja": ("animales_vivos", 0.95),
            "algo sin razon": ("animales_vivos", 0.90),
        },
    )
    assert report["out_of_scope"]["unknown"] == {"rows": 1, "accepted_at_standard_tau1": 1}


def test_a_rule_answered_gold_row_is_counted_and_not_scored(monkeypatch, bundle_dir):
    rows = [IN_SCOPE, _row("d", "VIATICOS A CARLOS M", "servicios")]
    report = _evaluate_scripted(
        monkeypatch,
        bundle_dir,
        rows,
        {
            "ovejas vivas de granja": ("animales_vivos", 0.95),
            "viaticos a carlos m": ("animales_vivos", 0.95),
        },
    )
    assert report["rule_answered"] == 1
    assert report["evaluated"] == 1 and [r["key"] for r in report["rows"]] == ["k"]


def test_an_out_of_scope_row_the_rules_answer_is_not_counted_as_tier_one_accepted(
    monkeypatch, bundle_dir
):
    rows = [IN_SCOPE, _row("d", "VIATICOS A CARLOS M", None, "not_goods_or_services")]
    report = _evaluate_scripted(
        monkeypatch,
        bundle_dir,
        rows,
        {
            "ovejas vivas de granja": ("animales_vivos", 0.95),
            "viaticos a carlos m": ("animales_vivos", 0.95),
        },
    )
    assert report["rule_answered"] == 1
    assert report["out_of_scope"]["not_goods_or_services"] == {
        "rows": 0,
        "accepted_at_standard_tau1": 0,
    }


def _allocation_main(tmp_path, bundle_dir, gold_rows, strata, alloc_strata):
    (tmp_path / "gold.jsonl").write_text(
        "".join(json.dumps({"source": "hitl_review", **row}) + "\n" for row in gold_rows),
        encoding="utf-8",
    )
    (tmp_path / "alloc.json").write_text(
        json.dumps({"sizes": {"2000": {"strata": alloc_strata}}}), encoding="utf-8"
    )
    (tmp_path / "strata.jsonl").write_text(
        "".join(json.dumps({"key": k, "stratum": s}) + "\n" for k, s in strata.items()),
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    return [
        "--bundle",
        str(bundle_dir),
        "--gold",
        str(tmp_path / "gold.jsonl"),
        "--allocation",
        str(tmp_path / "alloc.json"),
        "--strata",
        str(tmp_path / "strata.jsonl"),
        "--json",
        str(out),
    ], out


def test_the_allocation_guard_sees_an_out_of_scope_gold_row(tmp_path, bundle_dir):
    argv, _ = _allocation_main(
        tmp_path,
        bundle_dir,
        [
            {"key": "k", "description": "ovejas vivas de granja", "category": "animales_vivos"},
            {
                "key": "z",
                "description": "falta de datos aqui",
                "category": None,
                "reason": "insufficient_information",
            },
        ],
        strata={"k": "x"},
        alloc_strata={"x": {"available": 100, "quota": 5}},
    )
    with pytest.raises(SystemExit, match="has no stratum"):
        main(argv)


def test_weights_stay_aligned_to_the_scored_rows_around_gated_and_out_of_scope_rows(
    tmp_path, bundle_dir
):
    argv, out = _allocation_main(
        tmp_path,
        bundle_dir,
        [
            {"key": "d", "description": "VIATICOS A CARLOS M", "category": "material_textil"},
            {
                "key": "o",
                "description": "falta de datos aqui",
                "category": None,
                "reason": "insufficient_information",
            },
            {"key": "k", "description": "ovejas vivas de granja", "category": "animales_vivos"},
            {"key": "m", "description": "ovejas vivas de granja", "category": "material_textil"},
        ],
        strata={"d": "x", "o": "x", "k": "x", "m": "y"},
        alloc_strata={"x": {"available": 100, "quota": 5}, "y": {"available": 40, "quota": 1}},
    )
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert [r["key"] for r in report["rows"]] == ["k", "m"]
    assert [r["predicted"] for r in report["rows"]] == ["animales_vivos", "animales_vivos"]
    assert report["rule_answered"] == 1
    assert report["reweighted"]["accuracy"] == pytest.approx(20 / 60)


def test_out_of_scope_acceptance_is_none_when_the_standard_band_is_missing():
    from training.tier1.evaluate_gold import _out_of_scope

    rows = [
        {
            **_row("a", "falta de datos aqui", None, "insufficient_information"),
            "normalized": "falta de datos aqui",
        }
    ]
    tally = _out_of_scope(_Scripted({"falta de datos aqui": ("animales_vivos", 0.99)}), rows, None)
    assert tally["insufficient_information"] == {"rows": 1, "accepted_at_standard_tau1": None}
    assert tally["unknown"] == {"rows": 0, "accepted_at_standard_tau1": None}
