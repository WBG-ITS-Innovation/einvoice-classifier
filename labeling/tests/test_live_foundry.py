import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import pytest

import labeling.__main__ as cli
from einvoice.llm.foundry import FoundryProvider
from einvoice.llm.provider import LlmProvider, ProviderUnavailable
from labeling.aws_bedrock import BedrockProvider
from labeling.batch_records import Variant, read_manifest
from labeling.io import _rows, write_keyed
from labeling.keys import KeyedItem
from labeling.live import RetryCount, run_live
from labeling.prompt import ARTICLES_MARKER
from labeling.spend import Prices, SpendLedger, Usage
from labeling.tests.batch_fakes import FakeConverse, FakeFoundry, foundry_status
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
PRICES = Prices(input=1.0, output=5.0)
ONE_CALL = PRICES.cost(Usage(100, 50, 1000, 0))
Deployment = tuple[FakeFoundry, list[dict[str, Any]]]


def _items(count: int) -> list[KeyedItem]:
    return [
        KeyedItem(
            key=f"k{n:03d}",
            representative=("descuento" if n % 7 == 0 else f"aceite marca {n}"),
            raw_count=1,
        )
        for n in range(count)
    ]


def _foundry(
    client: FakeFoundry,
    *,
    effort: str = "low",
    waits: Callable[[float], None] | None = None,
    max_retries: int = 8,
) -> FoundryProvider:
    return FoundryProvider(
        endpoint="https://example-resource.example/anthropic/",
        model="claude-haiku-5-5",
        api_key="test-key",
        effort=effort,
        client=client,
        sleep=waits if waits is not None else (lambda seconds: None),
        max_retries=max_retries,
    )


def _run(
    tmp_path: Path,
    provider: LlmProvider,
    *,
    thinking: str = "low",
    items: list[KeyedItem] | None = None,
    waits: RetryCount | None = None,
    cap: float = 10.0,
) -> dict[str, Any]:
    return run_live(
        tmp_path / "run",
        items if items is not None else _items(12),
        TAXONOMY,
        provider=provider,
        run_id="gold-foundry",
        region=None,
        variants=[Variant("names", 5)],
        excerpts_path=None,
        guidelines_version=None,
        thinking=thinking,
        prices=PRICES,
        ledger=SpendLedger(tmp_path / "spend.json", cap_usd=cap),
        waits=waits,
    )


def _merged(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return {row["key"]: row for _n, row in _rows(tmp_path / "run" / "merged.jsonl")}


def _spent(tmp_path: Path) -> float:
    return SpendLedger(tmp_path / "spend.json", cap_usd=10).spent


def test_a_foundry_run_answers_every_item_and_records_its_provider(tmp_path: Path) -> None:
    client = FakeFoundry()
    report = _run(tmp_path, _foundry(client))
    rows = _merged(tmp_path)
    assert len(rows) == 12 and not any(row["unanswered"] for row in rows.values())
    assert rows["k007"]["abstained"] is True
    assert rows["k008"]["category"] == "aceites_y_grasas"
    assert report["names@5"]["calls"] == 3
    manifest = read_manifest(tmp_path / "run")
    assert (manifest.provider, manifest.body_format, manifest.model_id, manifest.region) == (
        "foundry",
        "messages",
        "claude-haiku-5-5",
        None,
    )


def test_the_endpoint_and_key_are_never_written_into_the_run(tmp_path: Path) -> None:
    _run(tmp_path, _foundry(FakeFoundry()))
    written = "".join(
        path.read_text(encoding="utf-8") for path in (tmp_path / "run").rglob("*") if path.is_file()
    )
    assert "example-resource" not in written and "test-key" not in written


def test_every_foundry_call_sends_one_cached_system_block_without_items(tmp_path: Path) -> None:
    client = FakeFoundry()
    _run(tmp_path, _foundry(client))
    systems = {json.dumps(call["system"]) for call in client.calls}
    assert len(systems) == 1
    (block,) = client.calls[0]["system"]
    assert block["cache_control"] == {"type": "ephemeral"}
    assert ARTICLES_MARKER not in block["text"] and "aceite marca" not in block["text"]


def test_the_effort_reaches_the_request_and_raises_max_tokens(tmp_path: Path) -> None:
    client = FakeFoundry()
    _run(tmp_path, _foundry(client, effort="low"))
    assert client.calls[0]["output_config"] == {"effort": "low"}
    assert client.calls[0]["max_tokens"] == 40 * 5 + 200 + 4000


def test_with_thinking_off_no_thinking_tokens_are_added(tmp_path: Path) -> None:
    client = FakeFoundry()
    _run(tmp_path, _foundry(client, effort="off"), thinking="off")
    assert client.calls[0]["thinking"] == {"type": "disabled"}
    assert client.calls[0]["max_tokens"] == 40 * 5 + 200


def test_a_rejected_chunk_is_asked_one_item_at_a_time_and_the_rejected_item_left_unanswered(
    tmp_path: Path,
) -> None:
    client = FakeFoundry(rejects="aceite marca 3")
    report = _run(tmp_path, _foundry(client))
    rows = _merged(tmp_path)
    assert [key for key, row in rows.items() if row["unanswered"]] == ["k003"]
    assert report["names@5"]["failures"] == {"rejected": 1}
    assert report["names@5"]["fallback_calls"] == 5
    failures = [row for _n, row in _rows(tmp_path / "run" / "failures.jsonl")]
    assert [(f["keys"], f["reason"]) for f in failures] == [(["k003"], "rejected")]


def test_a_refusal_is_recorded_under_its_own_reason(tmp_path: Path) -> None:
    report = _run(tmp_path, _foundry(FakeFoundry(refuse_on="aceite marca 3")))
    assert report["names@5"]["failures"] == {"refusal": 1}
    assert _merged(tmp_path)["k003"]["unanswered"] is True


def test_throttling_is_retried_and_counted(tmp_path: Path) -> None:
    waits = RetryCount(sleep=lambda seconds: None)
    client = FakeFoundry(errors=[foundry_status(anthropic.RateLimitError, 429)])
    report = _run(tmp_path, _foundry(client, waits=waits), waits=waits)
    assert waits.count == 1
    assert report["names@5"]["calls"] == 3
    assert _spent(tmp_path) == pytest.approx(3 * ONE_CALL)


class _RecordingLedger(SpendLedger):
    def __init__(self, path: Path, *, cap_usd: float) -> None:
        super().__init__(path, cap_usd=cap_usd)
        self.reserved: list[float] = []

    def reserve(self, estimate_usd: float) -> None:
        self.reserved.append(estimate_usd)
        super().reserve(estimate_usd)


def _worst_case_of_one_call(tmp_path: Path) -> float:
    probe = tmp_path / "probe"
    probe.mkdir()
    client = FakeFoundry()
    ledger = _RecordingLedger(probe / "spend.json", cap_usd=10.0)
    run_live(
        probe / "run",
        _items(5),
        TAXONOMY,
        provider=_foundry(client),
        run_id="probe",
        region=None,
        variants=[Variant("names", 5)],
        excerpts_path=None,
        guidelines_version=None,
        thinking="low",
        prices=PRICES,
        ledger=ledger,
    )
    (worst,) = ledger.reserved
    return worst


def test_an_attempt_that_may_have_been_billed_is_charged_its_worst_case(tmp_path: Path) -> None:
    worst = _worst_case_of_one_call(tmp_path)
    client = FakeFoundry(errors=[foundry_status(anthropic.InternalServerError, 500)])
    _run(tmp_path, _foundry(client), items=_items(5))
    assert _spent(tmp_path) == pytest.approx(ONE_CALL + worst)
    (usage,) = [row for _n, row in _rows(tmp_path / "run" / "usage.jsonl")]
    assert usage["uncertain_attempts"] == 1
    assert usage["cost_usd"] == pytest.approx(ONE_CALL + worst)


def test_an_unreachable_deployment_stops_the_run_and_charges_only_what_may_have_been_billed(
    tmp_path: Path,
) -> None:
    worst = _worst_case_of_one_call(tmp_path)
    errors = [foundry_status(anthropic.InternalServerError, 500)] * 3
    client = FakeFoundry(errors=errors)
    with pytest.raises(ProviderUnavailable, match="after 3 attempts"):
        _run(tmp_path, _foundry(client, max_retries=2), items=_items(5))
    assert _spent(tmp_path) == pytest.approx(3 * worst)
    assert all(row["unanswered"] for row in _merged(tmp_path).values())


def test_a_bedrock_run_is_not_resumed_on_foundry(tmp_path: Path) -> None:
    run_live(
        tmp_path / "run",
        _items(12),
        TAXONOMY,
        provider=BedrockProvider(FakeConverse(), "claude-haiku-5-5", thinking="low"),
        run_id="gold-foundry",
        region=None,
        variants=[Variant("names", 5)],
        excerpts_path=None,
        guidelines_version=None,
        thinking="low",
        prices=PRICES,
        ledger=SpendLedger(tmp_path / "spend.json", cap_usd=10.0),
    )
    with pytest.raises(ValueError, match=r"different configuration \(body_format, provider\)"):
        _run(tmp_path, _foundry(FakeFoundry()))


def test_a_bedrock_manifest_written_before_providers_existed_still_resumes(tmp_path: Path) -> None:
    def bedrock_run(client: FakeConverse) -> dict[str, Any]:
        return run_live(
            tmp_path / "run",
            _items(12),
            TAXONOMY,
            provider=BedrockProvider(client, "anthropic.claude-haiku-5-5"),
            run_id="gold-haiku",
            region="us-east-1",
            variants=[Variant("names", 5)],
            excerpts_path=None,
            guidelines_version=None,
            thinking=None,
            prices=PRICES,
            ledger=SpendLedger(tmp_path / "spend.json", cap_usd=10.0),
        )

    bedrock_run(FakeConverse())
    path = tmp_path / "run" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["provider"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    second = FakeConverse()
    bedrock_run(second)
    assert read_manifest(tmp_path / "run").provider == "bedrock"
    assert second.calls == []


@pytest.fixture
def items(tmp_path: Path) -> Path:
    path = tmp_path / "gold-sendable.jsonl"
    write_keyed(path, _items(6))
    return path


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch) -> Deployment:
    client = FakeFoundry()
    opened: list[dict[str, Any]] = []

    def open_client(**kwargs: Any) -> FakeFoundry:
        opened.append(kwargs)
        return client

    monkeypatch.setattr(anthropic, "AnthropicFoundry", open_client)
    monkeypatch.setenv("EINVOICE_TIER3_LLM_ENDPOINT", "https://example-resource.example/anthropic/")
    monkeypatch.setenv("EINVOICE_TIER3_LLM_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("EINVOICE_TIER3_LLM_API_KEY", "test-key")
    return client, opened


def _live(tmp_path: Path, items: Path, *extra: str) -> int:
    return cli.main(
        [
            "foundry",
            "live",
            "--items",
            str(items),
            "--run-dir",
            str(tmp_path / "run"),
            "--run-id",
            "gold-foundry",
            "--variant",
            "names@3",
            "--thinking",
            "low",
            "--price",
            "1,5,0.1,1.25",
            "--budget-usd",
            "10",
            "--spend-ledger",
            str(tmp_path / "spend.json"),
            *extra,
        ]
    )


def test_the_command_runs_on_the_deployment_the_tier3_settings_name(
    tmp_path: Path, items: Path, deployment: Deployment, capsys: pytest.CaptureFixture[str]
) -> None:
    client, opened = deployment
    assert _live(tmp_path, items, "--workers", "2") == 0
    assert [(o["base_url"], o["api_key"]) for o in opened] == [
        ("https://example-resource.example/anthropic/", "test-key")
    ]
    assert {call["model"] for call in client.calls} == {"claude-haiku-5-5"}
    assert len(client.calls) == 2
    assert "names@3: 6/6 answered" in capsys.readouterr().out
    assert read_manifest(tmp_path / "run").provider == "foundry"


def test_flags_override_the_tier3_settings(
    tmp_path: Path, items: Path, deployment: Deployment
) -> None:
    client, opened = deployment
    extra = ("--endpoint", "https://other.example/anthropic/", "--model-id", "claude-sonnet-5-5")
    assert _live(tmp_path, items, *extra) == 0
    assert opened[0]["base_url"] == "https://other.example/anthropic/"
    assert {call["model"] for call in client.calls} == {"claude-sonnet-5-5"}


@pytest.mark.parametrize(
    ("unset", "message"),
    [
        (
            "EINVOICE_TIER3_LLM_ENDPOINT",
            "--endpoint or EINVOICE_TIER3_LLM_ENDPOINT must name the Foundry deployment's endpoint",
        ),
        (
            "EINVOICE_TIER3_LLM_MODEL",
            "--model-id or EINVOICE_TIER3_LLM_MODEL must name the Foundry deployment's model-id",
        ),
        (
            "EINVOICE_TIER3_LLM_API_KEY",
            "EINVOICE_TIER3_LLM_API_KEY must hold the Foundry deployment's API key",
        ),
    ],
)
def test_a_missing_setting_is_refused_by_name_before_any_call(
    tmp_path: Path,
    items: Path,
    deployment: Deployment,
    monkeypatch: pytest.MonkeyPatch,
    unset: str,
    message: str,
) -> None:
    client, _opened = deployment
    monkeypatch.delenv(unset)
    with pytest.raises(SystemExit, match=message):
        _live(tmp_path, items)
    assert client.calls == []


def test_the_command_refuses_a_run_without_an_effort(
    tmp_path: Path, items: Path, deployment: Deployment, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["foundry", "live", "--items", str(items), "--run-dir", str(tmp_path / "run")]
    args += ["--run-id", "r", "--variant", "names@3", "--price", "1,5"]
    args += ["--budget-usd", "1", "--spend-ledger", str(tmp_path / "spend.json")]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "the following arguments are required: --thinking" in capsys.readouterr().err


def test_an_unreachable_deployment_ends_the_command_with_its_reason(
    tmp_path: Path, items: Path, deployment: Deployment
) -> None:
    client, _opened = deployment
    client.errors = [foundry_status(anthropic.AuthenticationError, 401)]
    with pytest.raises(SystemExit, match="refused the request with status 401"):
        _live(tmp_path, items)


@pytest.mark.parametrize("command", ["submit", "status", "collect", "realtime"])
def test_a_foundry_run_is_refused_by_the_bedrock_batch_commands(
    tmp_path: Path, command: str
) -> None:
    _run(tmp_path, _foundry(FakeFoundry()))
    args = ["bedrock", command, "--run-dir", str(tmp_path / "run")]
    if command == "submit":
        args += ["--bucket", "b", "--role-arn", "r"]
    with pytest.raises(
        SystemExit, match="gold-foundry ran on foundry, which has no Bedrock region"
    ):
        cli.main(args)


def test_a_foundry_run_cannot_be_retried_as_a_bedrock_batch(tmp_path: Path) -> None:
    from labeling.batch_records import prepare_retry

    _run(tmp_path, _foundry(FakeFoundry(refuse_on="aceite marca 3")))
    with pytest.raises(
        ValueError, match="gold-foundry ran on foundry, which has no Bedrock region"
    ):
        prepare_retry(
            tmp_path / "run",
            tmp_path / "retry",
            TAXONOMY,
            run_id="retry",
            min_records=1,
            max_records=100,
        )
