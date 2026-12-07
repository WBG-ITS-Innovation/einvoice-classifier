import pytest

import labeling.__main__ as cli
import labeling.cli.bedrock as cli_bedrock
from labeling.aws_bedrock import BedrockCallError
from labeling.io import _rows, write_keyed
from labeling.keys import KeyedItem
from labeling.tests.batch_fakes import FakeConverse

MODEL = "anthropic.claude-haiku-5-5"


@pytest.fixture
def items(tmp_path):
    path = tmp_path / "gold-sendable.jsonl"
    write_keyed(
        path,
        [
            KeyedItem(
                key=f"aceite clase {n}",
                representative="descuento" if n == 0 else f"aceite {n}",
                raw_count=1,
            )
            for n in range(6)
        ],
    )
    return path


@pytest.fixture
def fake(monkeypatch):
    client = FakeConverse()
    monkeypatch.setattr(cli_bedrock, "_bedrock_runtime", lambda region, connections=10: client)
    return client


def _live(tmp_path, items, run, *extra, budget="10"):
    return cli.main(
        [
            "bedrock",
            "live",
            "--items",
            str(items),
            "--run-dir",
            str(tmp_path / run),
            "--run-id",
            run,
            "--model-id",
            MODEL,
            "--region",
            "us-east-1",
            "--variant",
            "names@3",
            "--price",
            "0.1,0.5",
            "--budget-usd",
            budget,
            "--spend-ledger",
            str(tmp_path / "spend.json"),
            *extra,
        ]
    )


def test_two_thinking_settings_of_one_model_are_two_runs_each_recording_its_own(
    tmp_path, items, fake, capsys
):
    from labeling.batch_records import read_manifest

    assert _live(tmp_path, items, "gold-haiku-off", "--thinking", "off") == 0
    assert _live(tmp_path, items, "gold-haiku-low", "--thinking", "low") == 0
    assert "spent $" in capsys.readouterr().out
    assert [
        read_manifest(tmp_path / run).thinking for run in ("gold-haiku-off", "gold-haiku-low")
    ] == ["off", "low"]
    for run in ("gold-haiku-off", "gold-haiku-low"):
        rows = [row for _n, row in _rows(tmp_path / run / "merged.jsonl")]
        assert len(rows) == 6 and not any(row["unanswered"] for row in rows)


def test_a_run_stopped_by_the_cap_exits_1_and_says_so(tmp_path, items, fake, capsys):
    assert _live(tmp_path, items, "gold-haiku", budget="0.0001") == 1
    out = capsys.readouterr().out
    assert "stopped:" in out and "cap" in out
    assert fake.calls == []
    rows = [row for _n, row in _rows(tmp_path / "gold-haiku" / "merged.jsonl")]
    assert len(rows) == 6 and all(row["unanswered"] for row in rows)


def test_a_call_error_exits_with_its_message(tmp_path, items, monkeypatch):
    client = FakeConverse(
        error=BedrockCallError("ValidationException: output_config is not permitted")
    )
    monkeypatch.setattr(cli_bedrock, "_bedrock_runtime", lambda region, connections=10: client)
    with pytest.raises(SystemExit, match="ValidationException: output_config"):
        _live(tmp_path, items, "gold-haiku")


def test_a_bad_price_is_refused_before_any_call(tmp_path, items, fake):
    with pytest.raises(SystemExit, match="IN,OUT"):
        cli.main(
            [
                "bedrock",
                "live",
                "--items",
                str(items),
                "--run-dir",
                str(tmp_path / "r"),
                "--run-id",
                "r",
                "--model-id",
                MODEL,
                "--region",
                "us-east-1",
                "--variant",
                "names@3",
                "--price",
                "0.1",
                "--budget-usd",
                "10",
                "--spend-ledger",
                str(tmp_path / "spend.json"),
            ]
        )
    assert fake.calls == []
