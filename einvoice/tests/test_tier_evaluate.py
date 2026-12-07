import pytest

from einvoice.tests.test_tier2_classifier import _build
from einvoice.tier_evaluate import (
    compare_cascade,
    compare_tiers,
    evaluate_classifier,
    evaluate_index,
)
from einvoice.types import Prediction

ROWS = [
    {"normalized": "arroz blanco", "category": "alimentos"},
    {"normalized": "papel bond", "category": "papeleria"},
    {"normalized": "tornillo", "category": "ferreteria"},
    {"normalized": "arroz integral", "category": "papeleria"},
]


class ScriptedTier1:
    def __init__(self, answers):
        self._answers = answers

    name = "scripted-tier1"
    version = "scripted-tier1-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def classify(self, text, context):
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items):
        return [list(self._answers.get(text, [])) for text, _ in items]


def test_the_report_counts_what_it_evaluated(tmp_path):
    report = evaluate_index(_build(tmp_path), ROWS)

    assert report.evaluated == len(ROWS)
    assert 0.0 <= report.accuracy <= 1.0


def test_the_report_carries_a_precision_coverage_curve(tmp_path):
    report = evaluate_index(_build(tmp_path), ROWS)

    assert report.curve
    coverages = [coverage for _, _, coverage in report.curve]
    assert coverages == sorted(coverages, reverse=True)


def test_a_declining_classifier_is_counted_as_uncovered_not_as_wrong(tmp_path):
    rows = [*ROWS, {"normalized": "", "category": "alimentos"}]

    report = evaluate_index(_build(tmp_path), rows)

    assert report.evaluated == len(rows)
    assert report.answered == len(ROWS)
    assert report.curve[0][2] == pytest.approx(len(ROWS) / len(rows))


def test_operating_points_are_reported_for_the_policys_own_taus(tmp_path):
    from thresholds.schema import load_policy

    policy = load_policy("profiles/example/thresholds/v1.yaml")
    report = evaluate_index(_build(tmp_path), ROWS, policy=policy)

    assert report.operating_points
    for point in report.operating_points:
        assert {"band_id", "tau2", "precision", "coverage"} <= set(point)
    taus = {point["tau2"] for point in report.operating_points}
    assert taus == {band.tau2 for band in policy.bands}


def test_the_report_round_trips_to_plain_data(tmp_path):
    import json

    report = evaluate_index(_build(tmp_path), ROWS)

    json.dumps(report.to_dict())


def test_the_cascade_report_counts_escalations_rather_than_re_deciding_them(tmp_path):
    tier1 = ScriptedTier1(
        {
            "arroz blanco": [Prediction(category="alimentos", confidence=0.95)],
            "papel bond": [Prediction(category="alimentos", confidence=0.20)],
            "tornillo": [Prediction(category="ferreteria", confidence=0.99)],
            "arroz integral": [Prediction(category="alimentos", confidence=0.10)],
        }
    )

    report = compare_cascade(tier1, _build(tmp_path), ROWS, tau1=0.70, tau2=0.40)

    assert report.evaluated == 4
    assert report.escalated == 2


def test_the_cascade_report_says_how_many_items_tier_2_recovered(tmp_path):
    tier1 = ScriptedTier1(
        {
            "arroz blanco": [Prediction(category="alimentos", confidence=0.95)],
            "papel bond": [Prediction(category="alimentos", confidence=0.20)],
        }
    )
    rows = ROWS[:2]

    report = compare_cascade(tier1, _build(tmp_path), rows, tau1=0.70, tau2=0.40)

    assert report.escalated == 1
    assert report.recovered == 1
    assert report.recovered_correct == 1
    assert report.tier1_and_tier2["coverage"] > report.tier1_only["coverage"]


def test_a_recovered_answer_that_is_wrong_does_not_count_as_recovered_correct(tmp_path):
    tier1 = ScriptedTier1(
        {
            "arroz integral": [Prediction(category="alimentos", confidence=0.10)],
        }
    )

    report = compare_cascade(tier1, _build(tmp_path), [ROWS[3]], tau1=0.70, tau2=0.40)

    assert report.recovered == 1
    assert report.recovered_correct == 0


def test_a_tier_2_answer_below_tau2_does_not_count_as_recovered(tmp_path):
    tier1 = ScriptedTier1({"papel bond": [Prediction(category="alimentos", confidence=0.20)]})

    report = compare_cascade(tier1, _build(tmp_path), [ROWS[1]], tau1=0.70, tau2=0.999)

    assert report.escalated == 1
    assert report.recovered == 0
    assert report.tier1_and_tier2["coverage"] == report.tier1_only["coverage"]


def test_a_tier_2_decline_during_escalation_never_counts_as_recovered(tmp_path):
    tier1 = ScriptedTier1({"": [Prediction(category="alimentos", confidence=0.10)]})
    rows = [{"normalized": "", "category": "alimentos"}]

    report = compare_cascade(tier1, _build(tmp_path), rows, tau1=0.70, tau2=-2.0)

    assert report.escalated == 1
    assert report.recovered == 0


class ScriptedByText:
    name = "scripted"
    version = "scripted-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def __init__(self, answers):
        self._answers = answers
        self.seen: list[str] = []

    def classify(self, text, context):
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items):
        answers = []
        for text, _ in items:
            self.seen.append(text)
            answer = self._answers.get(text)
            answers.append([Prediction(category=answer[0], confidence=answer[1])] if answer else [])
        return answers


def test_three_tiers_each_see_only_what_the_previous_one_left():
    rows = [
        {"normalized": "a", "category": "one"},
        {"normalized": "b", "category": "two"},
        {"normalized": "c", "category": "three"},
    ]
    tier1 = ScriptedByText({"a": ("one", 0.95), "b": ("two", 0.10), "c": ("three", 0.10)})
    tier2 = ScriptedByText({"b": ("two", 0.90), "c": ("three", 0.10)})
    tier3 = ScriptedByText({"c": ("three", 0.95)})

    report = compare_tiers(
        [("tier1", tier1, 0.70), ("tier2", tier2, 0.60), ("tier3", tier3, 0.50)], rows
    )

    assert tier2.seen == ["b", "c"]
    assert tier3.seen == ["c"]
    assert [s["name"] for s in report.stages] == ["tier1", "tier2", "tier3"]


def test_each_stage_reports_the_coverage_it_reached():
    rows = [
        {"normalized": "a", "category": "one"},
        {"normalized": "b", "category": "two"},
        {"normalized": "c", "category": "three"},
    ]
    tier1 = ScriptedByText({"a": ("one", 0.95), "b": ("two", 0.10), "c": ("three", 0.10)})
    tier2 = ScriptedByText({"b": ("two", 0.90), "c": ("three", 0.10)})
    tier3 = ScriptedByText({"c": ("three", 0.95)})

    report = compare_tiers(
        [("tier1", tier1, 0.70), ("tier2", tier2, 0.60), ("tier3", tier3, 0.50)], rows
    )

    assert report.stages[0]["coverage"] == pytest.approx(1 / 3)
    assert report.stages[1]["coverage"] == pytest.approx(2 / 3)
    assert report.stages[2]["coverage"] == pytest.approx(1.0)


def test_the_two_tier_wrapper_still_returns_the_shape_it_always_did():
    rows = [{"normalized": "a", "category": "one"}, {"normalized": "b", "category": "two"}]
    tier1 = ScriptedByText({"a": ("one", 0.95), "b": ("two", 0.10)})
    tier2 = ScriptedByText({"b": ("two", 0.90)})

    report = compare_cascade(tier1, tier2, rows, tau1=0.70, tau2=0.60)

    assert set(report.to_dict()) == {
        "evaluated",
        "tier1_only",
        "tier1_and_tier2",
        "escalated",
        "recovered",
        "recovered_correct",
    }
    assert isinstance(report.escalated, int)


def test_a_row_tier1_scored_between_the_first_and_second_tau_still_reaches_tier3():
    rows = [{"normalized": "d", "category": "four"}]
    tier1 = ScriptedByText({"d": ("four", 0.65)})
    tier2 = ScriptedByText({})
    tier3 = ScriptedByText({"d": ("four", 0.95)})

    report = compare_tiers(
        [("tier1", tier1, 0.70), ("tier2", tier2, 0.60), ("tier3", tier3, 0.50)], rows
    )

    assert tier3.seen == ["d"]
    assert report.stages[2]["accepted"] == 1


def test_operating_points_carry_the_threshold_they_were_read_at():
    from thresholds.schema import load_policy

    policy = load_policy("profiles/example/thresholds/v1.yaml")
    classifier = ScriptedByText({row["normalized"]: (row["category"], 0.9) for row in ROWS})

    report = evaluate_classifier(classifier, ROWS, policy=policy, threshold_name="tau3")

    assert {point["threshold"] for point in report.operating_points} == {"tau3"}
    assert {point["tau3"] for point in report.operating_points} == {
        float(band.tau3) for band in policy.bands
    }
    assert all("tau2" not in point for point in report.operating_points)
