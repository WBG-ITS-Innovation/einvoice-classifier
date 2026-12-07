import pytest

from labeling.agreement import check_disjoint, compare


def test_overall_agreement_is_the_share_that_matched():
    report = compare(
        {"a": "alimentos", "b": "alimentos"},
        {"a": "alimentos", "b": "bebidas_alcoholicas"},
    )
    assert report.overall == pytest.approx(0.5)
    assert (report.agreed, report.disagreed) == (1, 1)


def test_agreement_is_reported_per_category():
    report = compare(
        {"a": "alimentos", "b": "alimentos", "c": "joyeria"},
        {"a": "alimentos", "b": "alimentos", "c": "alimentos"},
    )
    assert report.per_category["alimentos"].recall == pytest.approx(2 / 3)
    assert report.per_category["alimentos"].precision == pytest.approx(1.0)
    assert report.per_category["alimentos"].support == 3
    assert report.per_category["joyeria"].precision == pytest.approx(0.0)


def test_abstention_is_counted_apart_from_disagreement():
    report = compare({"a": None}, {"a": "alimentos"})
    assert (report.abstained, report.disagreed, report.agreed) == (1, 0, 0)


def test_agreeing_that_a_line_is_out_of_scope_counts_as_agreement():
    report = compare({"a": None}, {"a": None})
    assert report.agreed == 1
    assert report.abstained == 0


def test_a_key_missing_from_the_gold_set_is_refused():
    with pytest.raises(ValueError, match="not in the gold set"):
        compare({"a": "alimentos"}, {})


def test_a_category_present_only_in_predictions_still_appears():
    report = compare({"a": "joyeria"}, {"a": "alimentos"})
    assert "joyeria" in report.per_category
    assert report.per_category["joyeria"].support == 0


def test_an_empty_comparison_is_refused_rather_than_scoring_one():
    with pytest.raises(ValueError, match="no items"):
        compare({}, {})


def test_a_gold_key_appearing_in_the_corpus_is_refused():
    with pytest.raises(ValueError, match="2 gold keys"):
        check_disjoint(corpus_keys={"a", "b", "c"}, gold_keys={"a", "b"})


def test_disjoint_sets_pass():
    check_disjoint(corpus_keys={"a"}, gold_keys={"b"})


def test_attempted_reports_the_share_of_the_gold_set_covered():
    report = compare(
        {"a": "alimentos"},
        {"a": "alimentos", "b": "bebidas_alcoholicas", "c": "joyeria"},
    )
    assert report.overall == pytest.approx(1.0)
    assert report.attempted == pytest.approx(1 / 3)
