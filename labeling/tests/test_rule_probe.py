from labeling.keys import KeyedItem
from labeling.routing import Outcome, Routed
from labeling.rule_probe import probe_pattern

ROWS = [
    (
        KeyedItem("trn ach afiliados fecha", "Trn_ACH Afiliados 0009 Fecha:2025/06/23", 650),
        Routed(Outcome.PASS_THROUGH),
    ),
    (KeyedItem("pago prestamo", "PAGO PRESTAMO 9012345", 132), Routed(Outcome.PASS_THROUGH)),
    (KeyedItem("arroz blanco", "ARROZ BLANCO 5LB", 18), Routed(Outcome.PASS_THROUGH)),
    (
        KeyedItem("comision afiliados", "Comision Afiliados", 1800),
        Routed(Outcome.OUT_OF_SCOPE, rule="bank-commission"),
    ),
]


def test_probe_counts_only_pass_through_rows():
    result = probe_pattern(ROWS, r"\bach\b|\bprestamo\b")
    assert result.keys == 2 and result.raw_rows == 782
    assert result.key_share == 2 / 3
    assert result.raw_share == 782 / 800


def test_probe_samples_heaviest_first_then_random_without_repeats():
    result = probe_pattern(ROWS, r".", heaviest=1, random_draw=5, seed=0)
    assert result.sample[0].key == "trn ach afiliados fecha"
    assert len(result.sample) == 3
    assert len({i.key for i in result.sample}) == 3


def test_probe_reports_zero_for_a_pattern_matching_no_pass_through_row():
    result = probe_pattern(ROWS, r"zzz_no_such_token")
    assert result.keys == 0 and result.raw_rows == 0
    assert result.key_share == 0.0 and result.raw_share == 0.0
    assert result.sample == []


def test_sample_rule_takes_the_heaviest_then_a_seeded_random_draw():
    from labeling.rule_probe import sample_rule

    rows = [
        (KeyedItem(f"k{n}", f"K {n}", n + 1), Routed(Outcome.OUT_OF_SCOPE, rule="intake-x"))
        for n in range(30)
    ]
    rows += [
        (KeyedItem("other", "OTHER", 999), Routed(Outcome.OUT_OF_SCOPE, rule="intake-y")),
        (KeyedItem("pass", "PASS", 999), Routed(Outcome.PASS_THROUGH)),
    ]
    result = sample_rule(rows, "intake-x", heaviest=3, random_draw=4, seed=1)
    assert result.keys == 30 and result.raw_rows == sum(range(1, 31))
    assert [i.key for i in result.sample[:3]] == ["k29", "k28", "k27"]
    assert len(result.sample) == 7 and len({i.key for i in result.sample}) == 7
    again = sample_rule(rows, "intake-x", heaviest=3, random_draw=4, seed=1)
    assert [i.key for i in again.sample] == [i.key for i in result.sample]
    other = sample_rule(rows, "intake-x", heaviest=3, random_draw=4, seed=2)
    assert [i.key for i in other.sample] != [i.key for i in result.sample]
