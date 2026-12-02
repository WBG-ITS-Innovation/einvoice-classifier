import itertools

import numpy
import pytest

from einvoice.evaluation import (
    brier_score,
    coverage_at,
    expected_calibration_error,
    precision_coverage_curve,
    reliability_bins,
)


def test_coverage_is_the_fraction_at_or_above_the_threshold():
    assert coverage_at(numpy.array([0.2, 0.6, 0.9]), 0.6) == pytest.approx(2 / 3)


def test_a_threshold_nothing_clears_has_zero_coverage():
    assert coverage_at(numpy.array([0.2, 0.3]), 0.9) == 0.0


def test_the_curve_reports_precision_among_the_covered_only():
    y_true = numpy.array(["a", "a", "b", "b"])
    y_pred = numpy.array(["a", "b", "b", "a"])
    confidence = numpy.array([0.9, 0.8, 0.7, 0.1])

    curve = {
        t: (p, c)
        for t, p, c in precision_coverage_curve(
            y_true, y_pred, confidence, thresholds=numpy.array([0.0, 0.75])
        )
    }

    assert curve[0.0] == (pytest.approx(0.5), pytest.approx(1.0))
    assert curve[0.75] == (pytest.approx(0.5), pytest.approx(0.5))


def test_the_curve_reports_precision_one_where_coverage_is_zero():
    y_true = numpy.array(["a"])
    y_pred = numpy.array(["b"])
    confidence = numpy.array([0.1])

    curve = precision_coverage_curve(y_true, y_pred, confidence, thresholds=numpy.array([0.9]))

    assert curve == [(0.9, 1.0, 0.0)]


def test_a_perfectly_confident_and_correct_prediction_scores_zero_brier():
    assert brier_score(numpy.array([1.0, 1.0]), numpy.array([True, True])) == 0.0


def test_a_perfectly_confident_and_wrong_prediction_scores_one():
    assert brier_score(numpy.array([1.0]), numpy.array([False])) == 1.0


def test_reliability_bins_cover_the_unit_interval_without_gaps():
    bins = reliability_bins(numpy.array([0.05, 0.95]), numpy.array([False, True]), bins=10)

    assert len(bins) == 10
    assert bins[0].lower == 0.0
    assert bins[-1].upper == 1.0
    assert all(a.upper == b.lower for a, b in itertools.pairwise(bins))


def test_an_empty_bin_reports_a_count_of_zero_rather_than_an_accuracy():
    bins = reliability_bins(numpy.array([0.95]), numpy.array([True]), bins=10)

    assert bins[0].count == 0
    assert bins[0].accuracy == 0.0
    assert bins[-1].count == 1


def test_a_confidence_of_exactly_one_lands_in_the_last_bin():
    bins = reliability_bins(numpy.array([1.0]), numpy.array([True]), bins=4)

    assert bins[-1].count == 1
    assert sum(b.count for b in bins) == 1


def test_a_perfectly_calibrated_set_has_no_calibration_error():
    confidence = numpy.array([0.5] * 10)
    correct = numpy.array([True] * 5 + [False] * 5)

    assert expected_calibration_error(confidence, correct, bins=2) == pytest.approx(0.0)


def test_confident_and_wrong_shows_up_as_calibration_error():
    confidence = numpy.array([0.95] * 10)
    correct = numpy.array([False] * 10)

    assert expected_calibration_error(confidence, correct, bins=10) == pytest.approx(0.95)


def test_calibration_over_nothing_is_zero_rather_than_a_division_error():
    assert expected_calibration_error(numpy.array([]), numpy.array([])) == 0.0
