import json
from pathlib import Path

import pytest

from labeling.__main__ import main
from labeling.agree_cmd import run_agree


def _run(**overrides):
    kwargs = {
        "corpus_keys": set(),
        "gold_predictions": {"g1": "alimentos", "g2": "alimentos"},
        "gold": {"g1": "alimentos", "g2": "alimentos"},
        "min_agreement": 0.8,
    }
    kwargs.update(overrides)
    return run_agree(**kwargs)


def test_passes_when_agreement_clears_the_threshold_and_gold_is_disjoint():
    report, passed = _run(corpus_keys={"c1", "c2"})
    assert passed is True
    assert "1. overall agreement=1.000" in report
    assert "4. gold keys disjoint from the corpus: PASS" in report


def test_fails_when_agreement_is_below_the_threshold():
    _, passed = _run(gold_predictions={"g1": "joyeria"}, gold={"g1": "alimentos"})
    assert passed is False


def test_fails_when_a_gold_key_appears_in_the_corpus():
    with pytest.raises(ValueError, match="gold keys appear in the corpus"):
        _run(corpus_keys={"g1"})


def test_a_gold_key_without_a_prediction_fails_even_at_full_agreement_on_the_rest():
    report, passed = _run(gold_predictions={"g1": "alimentos"})
    assert passed is False
    assert "1 gold keys have no prediction" in report
    assert "1. overall agreement=1.000" in report


def test_an_abstained_prediction_agrees_with_a_gold_row_of_none():
    report, passed = _run(
        gold_predictions={"g1": "alimentos", "g2": None},
        gold={"g1": "alimentos", "g2": None},
    )
    assert passed is True
    assert "1. overall agreement=1.000" in report


def test_no_predictions_fails_criterion_one():
    report, passed = _run(gold_predictions={})
    assert passed is False
    assert "no predictions supplied" in report


def test_a_corpus_source_outside_the_labeller_sources_fails_provenance():
    report, passed = _run(corpus_sources={"rule_label", "hitl_review"})
    assert passed is False
    assert "3. provenance: FAIL" in report
    assert "hitl_review" in report


def test_labeller_sources_pass_provenance():
    report, passed = _run(corpus_sources={"rule_label", "llm_label"})
    assert passed is True
    assert "3. provenance: PASS" in report


@pytest.mark.parametrize("value", [0, -0.1, 1.5])
def test_min_agreement_must_be_in_zero_exclusive_to_one(value):
    with pytest.raises(ValueError, match=r"min_agreement must be in \(0, 1\]"):
        _run(min_agreement=value)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def files(tmp_path):
    corpus_row = {"key": "c1", "description": "c1", "category": "alimentos", "source": "llm_label"}
    return {
        "corpus": _jsonl(tmp_path / "corpus.jsonl", [corpus_row]),
        "oos": _jsonl(
            tmp_path / "oos.jsonl",
            [{"key": "c2", "description": "c2", "reason": "servicio", "source": "rule_label"}],
        ),
        "gold": _jsonl(
            tmp_path / "gold.jsonl",
            [
                {
                    "key": "aceite de oliva",
                    "description": "aceite de oliva",
                    "category": "alimentos",
                    "source": "hitl_review",
                },
                {
                    "key": "marisol quezada",
                    "description": "marisol quezada",
                    "category": None,
                    "source": "hitl_review",
                },
            ],
        ),
        "preds": _jsonl(
            tmp_path / "preds.jsonl",
            [
                {
                    "key": "aceite de oliva",
                    "description": "aceite de oliva",
                    "category": "alimentos",
                    "source": "llm_label",
                }
            ],
        ),
        "abstained": _jsonl(
            tmp_path / "abstained.jsonl",
            [
                {
                    "key": "marisol quezada",
                    "description": "marisol quezada",
                    "reason": "x",
                    "source": "llm_label",
                }
            ],
        ),
        "tmp": tmp_path,
    }


def _argv(files, *extra, min_agreement="0.9"):
    return [
        "agree",
        "--corpus",
        files["corpus"],
        "--corpus-out-of-scope",
        files["oos"],
        "--gold",
        files["gold"],
        "--gold-predictions",
        files["preds"],
        "--gold-predictions-abstained",
        files["abstained"],
        "--min-agreement",
        min_agreement,
        *extra,
    ]


def test_cli_exits_zero_when_every_hard_gate_passes(files, capsys):
    assert main(_argv(files)) == 0
    assert "1. overall agreement=1.000" in capsys.readouterr().out


def test_cli_exits_one_when_a_gold_key_has_no_prediction(files, capsys):
    _jsonl(Path(files["abstained"]), [])
    assert main(_argv(files)) == 1
    assert "1 gold keys have no prediction" in capsys.readouterr().out


def test_cli_refuses_a_gold_row_that_is_not_hitl_review(files):
    _jsonl(
        Path(files["gold"]),
        [
            {
                "key": "aceite de oliva",
                "description": "aceite de oliva",
                "category": "alimentos",
                "source": "llm_label",
            }
        ],
    )
    with pytest.raises(SystemExit, match="must have source 'hitl_review'"):
        main(_argv(files))


def test_cli_refuses_a_gold_key_in_the_corpus_out_of_scope_file(files):
    _jsonl(
        Path(files["oos"]),
        [
            {
                "key": "aceite de oliva",
                "description": "aceite de oliva",
                "reason": "x",
                "source": "rule_label",
            }
        ],
    )
    with pytest.raises(SystemExit, match="gold keys appear in the corpus"):
        main(_argv(files))


def test_cli_refuses_a_min_agreement_out_of_range(files):
    with pytest.raises(SystemExit, match=r"min_agreement must be in \(0, 1\]"):
        main(_argv(files, min_agreement="0"))


def test_cli_requires_min_agreement(files):
    argv = _argv(files)[:-2]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_a_missing_source_is_reported_as_missing_not_a_crash():
    report, passed = _run(corpus_sources={"rule_label", None})
    assert passed is False
    assert "<missing>" in report


def test_cli_fails_provenance_on_an_out_of_scope_file_source(files, capsys):
    _jsonl(
        Path(files["oos"]),
        [{"key": "c2", "description": "c2", "reason": "x", "source": "hitl_review"}],
    )
    assert main(_argv(files)) == 1
    assert "3. provenance: FAIL" in capsys.readouterr().out


def test_cli_refuses_a_repeated_gold_key(files):
    _jsonl(
        Path(files["gold"]),
        [{"key": "aceite de oliva", "category": "alimentos", "source": "hitl_review"}] * 2,
    )
    with pytest.raises(
        SystemExit,
        match=r"gold\.jsonl: 1 duplicate rows over 1 repeated keys, first 'aceite de oliva'",
    ):
        main(_argv(files))


def test_cli_refuses_a_repeated_prediction_key(files):
    _jsonl(
        Path(files["preds"]),
        [{"key": "aceite de oliva", "category": "alimentos", "source": "llm_label"}] * 2,
    )
    with pytest.raises(SystemExit, match=r"preds\.jsonl: 1 duplicate rows over 1 repeated keys"):
        main(_argv(files))


def test_cli_refuses_a_key_both_predicted_and_abstained(files):
    _jsonl(
        Path(files["abstained"]),
        [{"key": "aceite de oliva", "reason": "x", "source": "llm_label"}],
    )
    with pytest.raises(
        SystemExit,
        match=r"1 keys appear in both .*preds\.jsonl and .*abstained\.jsonl, first 'aceite de oliva'",
    ):
        main(_argv(files))


def test_cli_names_the_file_and_line_of_invalid_json(files):
    Path(files["corpus"]).write_text('{"key": "c1", "category": "a"}\nnot json\n')
    with pytest.raises(SystemExit, match=r"corpus\.jsonl line 2: not valid JSON"):
        main(_argv(files))


def test_cli_names_the_file_and_line_of_a_row_without_a_key(files):
    _jsonl(Path(files["oos"]), [{"reason": "x"}])
    with pytest.raises(SystemExit, match=r"oos\.jsonl line 1: row has no 'key'"):
        main(_argv(files))


def test_cli_names_the_file_and_line_of_a_row_without_a_category(files):
    _jsonl(Path(files["preds"]), [{"key": "aceite de oliva", "source": "llm_label"}])
    with pytest.raises(SystemExit, match=r"preds\.jsonl line 1: row has no 'category'"):
        main(_argv(files))
