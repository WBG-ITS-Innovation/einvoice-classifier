import json

import pytest

import labeling.__main__ as cli
from labeling.gold_split import split_gold

PER_DIEM = {
    "key": "viaticos a carlos m y pedro diaz",
    "description": "VIATICOS A CARLOS M Y PEDRO DIAZ",
    "category": "servicios_de_viajes_alimentacion_alojamiento_y_entretenimiento",
}
TOLLS = {
    "key": "k",
    "description": "PAGO DE PEAJE CAMION RUTA NORTE 07",
    "category": "servicios_de_ingenieria",
}
PASS = {"key": "marisol quezada", "description": "MARISOL QUEZADA", "category": None}
RULES_LINE = "1 gold rows answered by rules, scored separately (labeling gold-rules)"


def test_a_rule_caught_gold_row_is_checked_against_the_rule_and_left_out_of_model_gold():
    split = split_gold([PER_DIEM])
    assert split.model_gold == {}
    assert split.rule_checks[0].rule == "intake-per-diem" and split.rule_checks[0].agrees


def test_a_rule_disagreeing_with_gold_is_reported():
    check = split_gold([TOLLS]).rule_checks[0]
    assert not check.agrees
    assert check.ruled != check.gold


def test_a_different_out_of_scope_reason_still_agrees_and_is_recorded():
    row = {
        "key": "nota de credito",
        "description": "NOTA DE CREDITO",
        "category": None,
        "reason": "insufficient_information",
    }
    check = split_gold([row]).rule_checks[0]
    assert check.ruled is None and check.gold is None and check.agrees
    assert (
        check.ruled_reason == "not_goods_or_services"
        and check.gold_reason == "insufficient_information"
    )


def test_a_pass_through_row_goes_to_model_gold_out_of_scope_included():
    split = split_gold([PASS])
    assert split.model_gold == {"marisol quezada": None} and split.rule_checks == ()


def _gold(tmp_path, rows):
    path = tmp_path / "gold.jsonl"
    path.write_text("".join(json.dumps({**r, "source": "hitl_review"}) + "\n" for r in rows))
    return path


def test_gold_rules_prints_counts_and_every_disagreement(tmp_path, capsys):
    gold = _gold(tmp_path, [PER_DIEM, TOLLS, PASS])
    assert cli.main(["gold-rules", "--gold", str(gold), "--json", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    assert "2 gold rows caught by rules, 1 agree" in out
    assert "\tk\t" in out and "servicios_de_ingenieria" in out
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["caught"] == 2 and report["agreeing"] == 1 and len(report["disagreements"]) == 1


def test_agree_scores_the_labeller_on_model_rows_only_and_counts_the_rest(tmp_path, capsys):
    gold = _gold(tmp_path, [PER_DIEM, {**PASS, "category": "alimentos"}])
    preds = tmp_path / "p.jsonl"
    preds.write_text(
        json.dumps({"key": PER_DIEM["key"], "category": "aceites_y_grasas"})
        + "\n"
        + json.dumps({"key": "marisol quezada", "category": "alimentos"})
        + "\n"
    )
    abstained = tmp_path / "a.jsonl"
    abstained.write_text("")
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        json.dumps({"key": "other", "category": "alimentos", "source": "rule_label"}) + "\n"
    )
    code = cli.main(
        [
            "agree",
            "--corpus",
            str(corpus),
            "--gold",
            str(gold),
            "--gold-predictions",
            str(preds),
            "--gold-predictions-abstained",
            str(abstained),
            "--min-agreement",
            "0.9",
        ]
    )
    out = capsys.readouterr().out
    assert RULES_LINE in out
    assert "overall agreement=1.000" in out and "attempted=1.000" in out
    assert code == 0


def test_agree_still_refuses_a_rule_caught_gold_key_that_is_in_the_corpus(tmp_path):
    gold = _gold(tmp_path, [PER_DIEM, PASS])
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"key": "marisol quezada", "category": None}) + "\n")
    abstained = tmp_path / "a.jsonl"
    abstained.write_text("")
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        json.dumps({"key": PER_DIEM["key"], "category": "alimentos", "source": "rule_label"}) + "\n"
    )
    with pytest.raises(SystemExit, match="viaticos a carlos m y pedro diaz"):
        cli.main(
            [
                "agree",
                "--corpus",
                str(corpus),
                "--gold",
                str(gold),
                "--gold-predictions",
                str(preds),
                "--gold-predictions-abstained",
                str(abstained),
                "--min-agreement",
                "0.9",
            ]
        )


def test_gold_rules_lists_a_reason_difference_apart_from_the_disagreements(tmp_path, capsys):
    row = {
        "key": "nota de credito",
        "description": "NOTA DE CREDITO",
        "category": None,
        "reason": "insufficient_information",
    }
    gold = _gold(tmp_path, [row])
    assert cli.main(["gold-rules", "--gold", str(gold), "--json", str(tmp_path / "out.json")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "1 gold rows caught by rules, 1 agree"
    assert "1 reason differences" in lines[1]
    assert lines[2].startswith("reason\t") and lines[2].endswith(
        "\tnot_goods_or_services\tinsufficient_information"
    )
    assert not any(line.count("\t") == 3 and not line.startswith("reason") for line in lines)
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["disagreements"] == [] and len(report["reason_differences"]) == 1
