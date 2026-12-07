import dataclasses
import json
from decimal import Decimal

import pytest

from einvoice.classifiers import ScriptedClassifier
from einvoice.intake import parse_intake_rules
from einvoice.normalize import get_normalization
from einvoice.types import Prediction
from taxonomy.schema import load_taxonomy
from thresholds.schema import Band, ThresholdPolicy, load_policy, validate_policy
from training.operating_points import (
    ScoredRow,
    load_tier3_answers,
    lowest_meeting,
    main,
    score_gold,
    select,
    wilson_lower,
    write_policy,
)


def _row(t1_conf, right, *, reached=True, gold="a", t3=None, t3_conf=None, side="tune"):
    return ScoredRow(
        key=f"k{t1_conf}{right}{t3_conf}",
        side=side,
        gold=gold,
        reached=reached,
        t1="a" if right else "b",
        t1_conf=t1_conf,
        t3=t3,
        t3_conf=t3_conf,
    )


def _policy():
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="low",
        bands=[
            Band("low", Decimal(0), Decimal(100), 0.5, 0.45, 0.4),
            Band("high", Decimal(100), None, 0.9, 0.8, 0.7),
        ],
    )


def test_wilson_lower_matches_known_values():
    assert wilson_lower(90, 100) == pytest.approx(0.8256, abs=1e-4)
    assert wilson_lower(0, 0) == 0.0


def test_lowest_meeting_point_is_chosen_even_if_a_higher_one_fails():
    scored = [(0.95, True)] * 40 + [(0.96, False)] * 3 + [(0.5, True)] * 200
    choice = lowest_meeting(scored, 0.85, grid=[0.5, 0.95, 0.96])
    assert choice[0] == 0.5
    assert choice[1] == 243
    assert lowest_meeting(scored, 0.85, grid=[0.5, 0.96])[0] == 0.5
    assert lowest_meeting(scored, 0.85, grid=[0.96]) is None


def test_unreachable_target_writes_one_and_says_so(tmp_path):
    rows = [_row(0.99, i % 2 == 0) for i in range(50)]
    choices = select(rows, {"low": 0.85, "high": 0.97})
    assert choices["high"].tau1 == 1.0
    assert "tau1" in choices["high"].unreachable
    path = tmp_path / "v2.yaml"
    path.write_text(write_policy(_policy(), choices, version="v2", description="test"))
    policy = load_policy(str(path))
    assert validate_policy(policy) == []
    assert policy.by_id()["high"].tau1 == 1.0
    assert policy.by_id()["high"].tau2 == 0.8


def test_prelude_rows_are_not_tier_rows():
    rows = [_row(0.9, True) for _ in range(100)]
    with_prelude = rows + [_row(0.99, False, reached=False) for _ in range(100)]
    assert select(rows, {"low": 0.85})["low"] == select(with_prelude, {"low": 0.85})["low"]


def test_out_of_scope_gold_admitted_counts_wrong():
    rows = [_row(0.9, True) for _ in range(60)]
    rows += [
        ScoredRow(
            key=f"o{i}",
            side="tune",
            gold=None,
            reached=True,
            t1="a",
            t1_conf=0.9,
            t3=None,
            t3_conf=None,
        )
        for i in range(40)
    ]
    assert select(rows, {"low": 0.85})["low"].tau1_lower < 0.85


def test_tier3_residual_follows_band_tau1():
    rows = [_row(0.95, True) for _ in range(300)]
    rows += [_row(0.6, i < 80, t3="a", t3_conf=0.9) for i in range(100)]
    rows += [_row(0.3, False, t3="a", t3_conf=0.9) for _ in range(100)]
    choices = select(rows, {"low": 0.85, "high": 0.97})
    assert choices["low"].tau1 == 0.31
    assert choices["high"].tau1 == 0.61
    assert choices["low"].tau3_admitted == 100
    assert choices["high"].tau3_admitted == 200


def test_rows_from_the_test_half_never_choose():
    tune = [_row(0.9, True) for _ in range(100)] + [_row(0.5, False) for _ in range(100)]
    test = [_row(0.5, True, side="test") for _ in range(1000)]
    assert select(tune + test, {"low": 0.85})["low"].tau1 == 0.51


def test_a_row_exactly_at_tau1_is_tier_one_s_not_tier_three_s():
    rows = [_row(0.41, True, t3="a", t3_conf=0.9) for _ in range(100)]
    rows += [_row(0.4, False, t3="a", t3_conf=0.9) for _ in range(100)]
    choice = select(rows, {"low": 0.85})["low"]
    assert choice.tau1 == 0.41
    assert choice.tau3_admitted == 100


def _notes(tmp_path, base, choices):
    path = tmp_path / "v2.yaml"
    path.write_text(write_policy(base, choices, version="v2", description="test"))
    return {band.band_id: band.notes for band in load_policy(str(path)).bands}


def test_the_fallback_note_says_how_many_answers_one_still_admits(tmp_path):
    rows = [_row(1.0, i < 3) for i in range(4)] + [_row(0.5, False) for _ in range(100)]
    choices = select(rows, {"low": 0.85, "high": 0.97})
    assert choices["high"].tau1 == 1.0
    assert choices["high"].tau1_admitted == 4
    assert "for tau1; set to 1.0" in _notes(tmp_path, _policy(), choices)["high"]
    assert (
        "On the tune half 4 such answers reach it" in _notes(tmp_path, _policy(), choices)["high"]
    )


def test_the_fallback_note_says_when_nothing_reaches_one(tmp_path):
    choices = select([_row(0.5, False) for _ in range(100)], {"low": 0.85, "high": 0.97})
    assert "none does, so every answer escalates" in _notes(tmp_path, _policy(), choices)["high"]


def test_the_base_policy_s_notes_are_carried(tmp_path):
    base = _policy()
    base.bands[0] = Band(
        "low", Decimal(0), Decimal(100), 0.5, 0.45, 0.4, notes="why low is the fallback"
    )
    choices = select([_row(0.9, True) for _ in range(100)], {"low": 0.85, "high": 0.85})
    assert _notes(tmp_path, base, choices)["low"].startswith("why low is the fallback No threshold")


def test_a_base_policy_s_own_fallback_notes_are_not_carried_into_the_next(tmp_path):
    previous = _policy()
    previous.bands[0] = Band(
        "low", Decimal(0), Decimal(100), 0.5, 0.45, 0.4, notes="why low is the fallback"
    )
    rows = [_row(1.0, i < 3, t3="a", t3_conf=1.0) for i in range(4)] + [
        _row(0.5, False) for _ in range(100)
    ]
    path = tmp_path / "v1.yaml"
    path.write_text(
        write_policy(
            previous, select(rows, {"low": 0.97, "high": 0.97}), version="v1", description="test"
        )
    )
    base = load_policy(str(path))
    assert "4 such answers reach it" in base.by_id()["low"].notes
    notes = _notes(
        tmp_path, base, select([_row(0.5, False) for _ in range(100)], {"low": 0.97, "high": 0.97})
    )
    assert notes["low"].startswith(
        "why low is the fallback No threshold meets the low target on gold for tau1"
    )
    assert "4 such answers reach it" not in notes["low"]
    assert notes["low"].count("for tau1") == 1
    assert notes["high"].count("for tau1") == 1


def test_score_gold_skips_intake_and_numeric_rows():
    taxonomy = load_taxonomy("profiles/example/taxonomy/v1.yaml")
    rules = parse_intake_rules(
        {
            "version": "t",
            "taxonomy_version": taxonomy.version,
            "patterns": [
                {
                    "name": "comision",
                    "match": r"^comision\b",
                    "category": "servicios_financieros_y_de_seguros",
                },
                {
                    "name": "person",
                    "match": "^juan perez$",
                    "out_of_scope": "not_goods_or_services",
                },
            ],
        },
        taxonomy=taxonomy,
    )
    normalization = get_normalization("canonical-v1")
    texts = ["tornillo galvanizado", "juan perez", "12345", "silla plastica"]
    keys = {t: normalization.apply(t) for t in texts}
    tier1 = ScriptedClassifier(
        "t1",
        "1",
        taxonomy.version,
        {
            keys["tornillo galvanizado"]: [
                Prediction("ferreteria_industrial_y_componentes_de_fijacion", 0.9)
            ],
            keys["silla plastica"]: [Prediction("muebles_mobiliario_y_decoracion", 0.4)],
        },
    )
    tier3 = ScriptedClassifier(
        "t3",
        "1",
        taxonomy.version,
        {keys["silla plastica"]: [Prediction("muebles_mobiliario_y_decoracion", 0.8)]},
    )
    gold = [
        {"key": t, "description": t, "category": None if t == "juan perez" else "x", "side": "tune"}
        for t in texts
    ]
    scored = {
        r.key: r
        for r in score_gold(
            gold, normalization=normalization, intake_rules=rules, tier1=tier1, tier3=tier3
        )
    }
    assert [scored[t].reached for t in texts] == [True, False, False, True]
    assert scored["silla plastica"].t3 == "muebles_mobiliario_y_decoracion"
    assert scored["silla plastica"].t3_conf == 0.8
    assert scored["tornillo galvanizado"].t1_conf == 0.9


def _answers_run(path, rows):
    path.mkdir()
    with open(path / "answers.jsonl", "w", encoding="utf-8") as handle:
        for key, category, abstained in rows:
            handle.write(
                json.dumps(
                    {
                        "key": key,
                        "condition": "excerpts",
                        "record_size": 50,
                        "category": category,
                        "abstained": abstained,
                    }
                )
                + "\n"
            )
    return str(path)


def _tier1_for(texts, answers):
    taxonomy = load_taxonomy("profiles/example/taxonomy/v1.yaml")
    normalization = get_normalization("canonical-v1")
    keys = {t: normalization.apply(t) for t in texts}
    tier1 = ScriptedClassifier(
        "t1", "1", taxonomy.version, {keys[t]: [Prediction(c, p)] for t, (c, p) in answers.items()}
    )
    return normalization, tier1


def test_tier3_answers_are_scored_by_agreement(tmp_path):
    texts = ["tornillo galvanizado", "silla plastica", "lampara de mesa"]
    normalization, tier1 = _tier1_for(
        texts,
        {
            "tornillo galvanizado": ("ferreteria_industrial_y_componentes_de_fijacion", 0.7),
            "silla plastica": ("muebles_mobiliario_y_decoracion", 0.4),
            "lampara de mesa": ("suministros_electricos", 0.6),
        },
    )
    run = _answers_run(
        tmp_path / "run",
        [
            ("tornillo galvanizado", "ferreteria_industrial_y_componentes_de_fijacion", False),
            ("silla plastica", "suministros_electricos", False),
            ("lampara de mesa", None, True),
        ],
    )
    gold = [{"key": t, "description": t, "category": "x", "side": "tune"} for t in texts]
    scored = {
        r.key: r
        for r in score_gold(
            gold,
            normalization=normalization,
            intake_rules=None,
            tier1=tier1,
            tier3_answers=load_tier3_answers([run]),
        )
    }
    assert (scored["tornillo galvanizado"].t3, scored["tornillo galvanizado"].t3_conf) == (
        "ferreteria_industrial_y_componentes_de_fijacion",
        0.7,
    )
    assert (scored["silla plastica"].t3, scored["silla plastica"].t3_conf) == (
        "suministros_electricos",
        0.0,
    )
    assert (scored["lampara de mesa"].t3, scored["lampara de mesa"].t3_conf) == (None, None)


def test_tier3_answers_merge_runs_and_refuse_a_key_answered_two_ways(tmp_path):
    first = _answers_run(tmp_path / "a", [("k1", "alimentos", False), ("k2", None, True)])
    second = _answers_run(tmp_path / "b", [("k2", None, True), ("k3", "bebidas", False)])
    assert load_tier3_answers([first, second]) == {"k1": "alimentos", "k2": None, "k3": "bebidas"}
    clash = _answers_run(tmp_path / "c", [("k1", "bebidas", False)])
    with pytest.raises(
        ValueError, match="key 'k1' is answered twice, as 'alimentos' and as 'bebidas'"
    ):
        load_tier3_answers([first, clash])


def test_tier3_answers_read_only_the_named_condition(tmp_path):
    run = _answers_run(tmp_path / "run", [("k1", "alimentos", False)])
    with open(f"{run}/answers.jsonl", "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "key": "k1",
                    "condition": "bare",
                    "record_size": 50,
                    "category": "bebidas",
                    "abstained": False,
                }
            )
            + "\n"
        )
    assert load_tier3_answers([run]) == {"k1": "alimentos"}
    assert load_tier3_answers([run], condition="bare@50") == {"k1": "bebidas"}


def test_a_reached_row_without_a_tier3_answer_refuses(tmp_path):
    texts = ["tornillo galvanizado", "silla plastica", "12345"]
    normalization, tier1 = _tier1_for(
        texts, {"tornillo galvanizado": ("suministros_electricos", 0.7)}
    )
    run = _answers_run(
        tmp_path / "run", [("tornillo galvanizado", "suministros_electricos", False)]
    )
    gold = [{"key": t, "description": t, "category": "x", "side": "tune"} for t in texts]
    with pytest.raises(ValueError, match="1 gold row reaching the tiers has no tier-3 answer"):
        score_gold(
            gold,
            normalization=normalization,
            intake_rules=None,
            tier1=tier1,
            tier3_answers=load_tier3_answers([run]),
        )


def test_select_describes_each_band_held_out_on_the_test_half(tmp_path):
    rows = [_row(0.9, True) for _ in range(100)] + [
        _row(0.5, False, t3="b", t3_conf=0.0) for _ in range(100)
    ]
    rows += [_row(0.9, i < 45, side="test") for i in range(50)]
    rows += [_row(0.5, True, side="test", t3="a", t3_conf=0.4) for _ in range(10)]
    scored = tmp_path / "scored.jsonl"
    scored.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in rows))
    base = tmp_path / "base.yaml"
    base.write_text(
        write_policy(
            _policy(), select(rows, {"low": 0.85, "high": 0.85}), version="v1", description="base"
        )
    )
    out = tmp_path / "v2.yaml"
    main(
        [
            "select",
            "--scored",
            str(scored),
            "--base-policy",
            str(base),
            "--version",
            "v2",
            "--provenance",
            "Scored: invented.",
            "--out",
            str(out),
            "--report",
            str(tmp_path / "report.json"),
        ]
    )
    description = " ".join(load_policy(str(out)).description.split())
    assert (
        "Held out on the test half (60 lines reaching the tiers). low: tau1 0.51 admits 50 at precision "
        f"0.900, Wilson lower {wilson_lower(45, 50):.3f}; tau3 1.0 admits none."
    ) in description


def test_tier3_answers_and_a_tier3_model_refuse_together(tmp_path):
    texts = ["tornillo galvanizado"]
    normalization, tier1 = _tier1_for(
        texts, {"tornillo galvanizado": ("suministros_electricos", 0.7)}
    )
    gold = [{"key": t, "description": t, "category": "x", "side": "tune"} for t in texts]
    with pytest.raises(ValueError, match="score tier 3 from a model or from answers, not both"):
        score_gold(
            gold,
            normalization=normalization,
            intake_rules=None,
            tier1=tier1,
            tier3=tier1,
            tier3_answers={},
        )


def _residual_rows():
    rows = [_row(0.9, True) for _ in range(100)]
    rows += [_row(0.5, False, t3="a", t3_conf=0.8) for _ in range(40)]
    rows += [_row(0.5, False, t3="b", t3_conf=0.6) for _ in range(10)]
    return rows


def test_a_tau3_target_moves_tau3_and_leaves_tau1_on_the_band_s_target():
    rows = _residual_rows()

    by_band = select(rows, {"high": 0.95})["high"]
    lowered = select(rows, {"high": 0.95}, {"high": 0.90})["high"]

    assert (by_band.tau1, by_band.tau3, by_band.unreachable) == (0.51, 1.0, ("tau3",))
    assert (lowered.tau1, lowered.tau3, lowered.tau3_admitted) == (0.51, 0.61, 40)
    assert lowered.tau3_lower == pytest.approx(wilson_lower(40, 40))


def _select(tmp_path, *extra):
    rows = _residual_rows()
    scored = tmp_path / "scored.jsonl"
    scored.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in rows))
    base = tmp_path / "base.yaml"
    base.write_text(
        write_policy(
            _policy(), select(rows, {"low": 0.85, "high": 0.95}), version="v1", description="base"
        )
    )
    out = tmp_path / "v2.yaml"
    main(
        [
            "select",
            "--scored",
            str(scored),
            "--base-policy",
            str(base),
            "--version",
            "v2",
            "--provenance",
            "Scored: invented.",
            "--out",
            str(out),
            "--report",
            str(tmp_path / "report.json"),
            *extra,
        ]
    )
    return load_policy(str(out)), json.loads((tmp_path / "report.json").read_text())


def test_select_records_a_tau3_target_in_the_policy_and_the_report(tmp_path):
    policy, report = _select(tmp_path, "--tau3-target", "high=0.9")

    assert policy.by_id()["high"].tau3 == 0.61
    assert "tau3 meets its own target instead (low 0.85, high 0.9)." in " ".join(
        policy.description.split()
    )
    assert report["tune"]["high"]["tau3_target"] == 0.9
    assert report["tune"]["high"]["target"] == 0.95


@pytest.mark.parametrize("pair", ["high", "high=x", "high=0", "high=1.2", "middle=0.9"])
def test_a_malformed_tau3_target_is_refused(tmp_path, pair):
    with pytest.raises(SystemExit, match="--tau3-target takes BAND=PRECISION"):
        _select(tmp_path, "--tau3-target", pair)
