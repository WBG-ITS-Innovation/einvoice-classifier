import threading

import pytest

from labeling import live
from labeling.aws_bedrock import BedrockCallError, BedrockProvider, Usage, thinking_fields
from labeling.batch_collect import merge
from labeling.batch_records import Variant, read_manifest
from labeling.io import _rows
from labeling.keys import KeyedItem
from labeling.live import run_live
from labeling.ports import LabelRequest
from labeling.prompt import ARTICLES_MARKER, build_prompt
from labeling.spend import Prices, SpendLedger, worst_case
from labeling.tests.batch_fakes import _ITEM, FakeConverse
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
PRICES = Prices(input=1.0, output=5.0)


def _items(count):
    return [
        KeyedItem(
            key=f"k{n:03d}",
            representative=("descuento" if n % 7 == 0 else f"aceite marca {n}"),
            raw_count=1,
        )
        for n in range(count)
    ]


_NAMES_5 = (Variant("names", 5),)


def _run(
    tmp_path,
    client,
    *,
    items=None,
    variants=_NAMES_5,
    cap=10.0,
    model_id="anthropic.claude-haiku-5-5",
    thinking=None,
    run_dir=None,
    workers=1,
):
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=cap)
    return run_live(
        run_dir or tmp_path / "run",
        items if items is not None else _items(12),
        TAXONOMY,
        provider=BedrockProvider(client, model_id, thinking=thinking),
        run_id="gold-haiku",
        region="us-east-1",
        variants=list(variants),
        excerpts_path=None,
        guidelines_version=None,
        thinking=thinking,
        prices=PRICES,
        ledger=ledger,
        workers=workers,
    )


def _merged(run_dir):
    return [row for _n, row in _rows(run_dir / "merged.jsonl")]


def test_every_item_of_every_variant_is_answered_under_its_own_key(tmp_path):
    client = FakeConverse()
    report = _run(tmp_path, client, variants=[Variant("names", 5), Variant("names", 12)])
    rows = _merged(tmp_path / "run")
    assert len(rows) == 24
    assert not any(row["unanswered"] for row in rows)
    by_slot = {(row["record_size"], row["key"]): row for row in rows}
    assert by_slot[(5, "k007")]["abstained"] is True
    assert by_slot[(12, "k008")]["category"] == "aceites_y_grasas"
    assert len(client.calls) == 3 + 1
    assert report["names@5"]["answered_items"] == 12
    assert report["_stopped"] is None


def test_the_system_block_is_identical_on_every_call_and_carries_no_item(tmp_path):
    client = FakeConverse()
    _run(tmp_path, client)
    systems = {call["system"][0]["text"] for call in client.calls}
    assert len(systems) == 1
    (system,) = systems
    assert ARTICLES_MARKER not in system
    assert "aceite marca" not in system
    assert all(call["system"][-1] == {"cachePoint": {"type": "default"}} for call in client.calls)


@pytest.mark.parametrize(
    "model_id", ["us.openai.gpt-6-sol", "us.openai.gpt-6-luna", "openai.gpt-oss-120b-1:0"]
)
def test_a_model_that_refuses_a_cache_point_is_sent_none(tmp_path, model_id):
    client = FakeConverse()
    _run(tmp_path, client, model_id=model_id)
    assert client.calls
    assert all(
        call["system"] == [{"text": client.calls[0]["system"][0]["text"]}] for call in client.calls
    )


@pytest.mark.parametrize(
    "model_id", ["us.openai.gpt-6.1-sol", "us.openai.gpt-5.6-sol", "us.anthropic.claude-haiku-5-5"]
)
def test_a_model_that_accepts_a_cache_point_is_sent_one_since_sol_reads_its_cache_only_with_it(
    tmp_path, model_id
):
    client = FakeConverse()
    _run(tmp_path, client, model_id=model_id)
    assert client.calls
    assert all(call["system"][-1] == {"cachePoint": {"type": "default"}} for call in client.calls)


def test_a_failed_chunk_is_answered_one_item_per_call(tmp_path):
    client = FakeConverse(wrong_count_on=5)
    report = _run(tmp_path, client)
    rows = _merged(tmp_path / "run")
    assert not any(row["unanswered"] for row in rows)
    assert len(client.calls) == 3 + 10
    assert report["names@5"]["failures"] == {"wrong_count": 2}
    assert report["names@5"]["fallback_calls"] == 10
    assert report["names@5"]["answered_records"] == 1


def test_a_refused_item_is_counted_and_left_unanswered_never_dropped(tmp_path):
    client = FakeConverse(refuse_on="aceite marca 3")
    report = _run(tmp_path, client)
    rows = {row["key"]: row for row in _merged(tmp_path / "run")}
    assert len(rows) == 12
    assert rows["k003"]["unanswered"] is True
    assert sum(row["unanswered"] for row in rows.values()) == 1
    assert report["names@5"]["failures"] == {"refusal": 1}
    assert report["names@5"]["unanswered_items"] == 1
    failures = [row for _n, row in _rows(tmp_path / "run" / "failures.jsonl")]
    assert [f["keys"] for f in failures] == [["k003"]]
    assert failures[0]["reason"] == "refusal"


def test_usage_and_cost_are_summed_per_variant_and_into_the_ledger(tmp_path):
    client = FakeConverse()
    report = _run(tmp_path, client)
    one_call = PRICES.cost(Usage(100, 50, 1000, 0))
    assert report["names@5"]["calls"] == 3
    assert report["names@5"]["input_tokens"] == 300
    assert report["names@5"]["cache_read_tokens"] == 3000
    assert report["names@5"]["cost_usd"] == pytest.approx(3 * one_call)
    assert SpendLedger(tmp_path / "spend.json", cap_usd=10).spent == pytest.approx(3 * one_call)
    usage_rows = [row for _n, row in _rows(tmp_path / "run" / "usage.jsonl")]
    assert len(usage_rows) == 3
    assert usage_rows[0]["cost_usd"] == pytest.approx(one_call)


def _room_for_one_call():
    chunk = _items(12)[:5]
    prompt = build_prompt(TAXONOMY, [LabelRequest(text=i.representative) for i in chunk])
    system, marker, rest = prompt.partition(ARTICLES_MARKER)
    return worst_case(PRICES, system=system, user=marker + rest, max_tokens=40 * 5 + 200) + 1e-4


def test_the_cap_stops_the_run_before_a_call_that_could_cross_it(tmp_path):
    client = FakeConverse()
    cap = _room_for_one_call()
    report = _run(tmp_path, client, cap=cap)
    assert "cap" in report["_stopped"]
    assert len(client.calls) == 1
    spent = SpendLedger(tmp_path / "spend.json", cap_usd=10).spent
    assert spent == pytest.approx(PRICES.cost(Usage(100, 50, 1000, 0)))
    assert spent <= cap
    rows = _merged(tmp_path / "run")
    assert len(rows) == 12
    assert sum(row["unanswered"] for row in rows) == 7


def test_a_rerun_resumes_and_never_repeats_a_finished_call(tmp_path):
    _run(tmp_path, FakeConverse(), cap=_room_for_one_call())
    second = FakeConverse()
    report = _run(tmp_path, second, cap=10.0)
    assert len(second.calls) == 2
    assert not any(row["unanswered"] for row in _merged(tmp_path / "run"))
    assert report["names@5"]["calls"] == 3


def test_a_rerun_with_a_different_configuration_is_refused(tmp_path):
    _run(tmp_path, FakeConverse())
    with pytest.raises(ValueError, match="different configuration"):
        _run(tmp_path, FakeConverse(), model_id="anthropic.claude-sonnet-5-5")


def test_a_screened_item_is_refused_before_any_call(tmp_path):
    client = FakeConverse()
    items = [KeyedItem(key="k1", representative="pago a juan@example.com", raw_count=1)]
    with pytest.raises(ValueError, match="match the screen"):
        _run(tmp_path, client, items=items)
    assert client.calls == []


def test_a_call_error_stops_the_run_and_keeps_what_it_answered(tmp_path):
    client = FakeConverse(error=BedrockCallError("ValidationException: bad thinking field"))
    with pytest.raises(BedrockCallError, match="ValidationException"):
        _run(tmp_path, client)
    assert len(client.calls) == 1
    rows = _merged(tmp_path / "run")
    assert len(rows) == 12 and all(row["unanswered"] for row in rows)


def test_thinking_settings_reach_the_request_and_raise_max_tokens(tmp_path):
    client = FakeConverse()
    _run(tmp_path, client, thinking="low")
    request = client.calls[0]
    assert request["additionalModelRequestFields"] == thinking_fields("low")
    assert request["inferenceConfig"]["maxTokens"] > 40 * 5 + 200
    manifest = read_manifest(tmp_path / "run")
    assert manifest.mode == "live" and manifest.thinking == "low"


def test_thinking_fields_map_each_setting():
    assert thinking_fields(None) is None
    assert thinking_fields("off") == {"thinking": {"type": "disabled"}}
    assert thinking_fields("low") == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
    }
    with pytest.raises(ValueError, match="thinking"):
        thinking_fields("max")


def test_merge_reads_a_live_run_like_a_collected_batch_run(tmp_path):
    _run(tmp_path, FakeConverse())
    assert merge([tmp_path / "run"]) == _merged(tmp_path / "run")


def test_parallel_workers_answer_exactly_what_one_worker_does(tmp_path):
    one = _run(tmp_path / "one", FakeConverse(), items=_items(53), workers=1)
    many = _run(tmp_path / "many", FakeConverse(), items=_items(53), workers=4)
    assert _merged(tmp_path / "many" / "run") == _merged(tmp_path / "one" / "run")
    assert many["names@5"]["calls"] == one["names@5"]["calls"] == 11


def test_parallel_workers_never_cross_the_cap(tmp_path):
    client = FakeConverse()
    cap = 3 * _room_for_one_call()
    report = _run(tmp_path, client, items=_items(200), cap=cap, workers=8)
    assert "cap" in report["_stopped"]
    assert SpendLedger(tmp_path / "spend.json", cap_usd=10).spent <= cap
    sent = sum(
        len(_ITEM.findall(call["messages"][0]["content"][0]["text"])) for call in client.calls
    )
    assert sum(1 for row in _merged(tmp_path / "run") if not row["unanswered"]) == sent


def test_a_call_error_in_one_worker_stops_every_worker_and_keeps_finished_records(tmp_path):
    client = FakeConverse(error=BedrockCallError("ExpiredTokenException: expired"), error_after=4)
    with pytest.raises(BedrockCallError, match="ExpiredTokenException"):
        _run(tmp_path, client, items=_items(200), workers=4)
    finished = sum(1 for row in _merged(tmp_path / "run") if not row["unanswered"])
    assert finished == 5 * 4
    assert len(client.calls) < 40


def test_a_run_stopped_with_one_worker_resumes_with_many_and_never_repeats_a_call(tmp_path):
    _run(tmp_path, FakeConverse(), items=_items(53), cap=_room_for_one_call())
    second = FakeConverse()
    report = _run(tmp_path, second, items=_items(53), cap=10.0, workers=4)
    assert len(second.calls) == 10
    assert not any(row["unanswered"] for row in _merged(tmp_path / "run"))
    assert report["names@5"]["calls"] == 11


def test_a_rule_reaches_every_call_in_the_cached_system_block(tmp_path):
    rule = tmp_path / "rule.txt"
    rule.write_text("REGLA GENERAL DE PRUEBA\n", encoding="utf-8")
    client = FakeConverse()
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=10.0)
    run_live(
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
        ledger=ledger,
        rule_path=str(rule),
    )
    systems = {call["system"][0]["text"] for call in client.calls}
    assert len(systems) == 1 and "REGLA GENERAL DE PRUEBA" in next(iter(systems))
    assert read_manifest(tmp_path / "run").rule_path == str(rule)


def _with_manifest_fields(run_dir, **fields):
    import json

    path = run_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_manifest_written_while_the_retired_prompt_inputs_existed_still_loads(tmp_path):
    _run(tmp_path, FakeConverse())
    _with_manifest_fields(
        tmp_path / "run",
        families_path=None,
        neighbours_path=None,
        neighbours_sha256=None,
        codes_path=None,
    )
    assert read_manifest(tmp_path / "run").run_id == "gold-haiku"
    _run(tmp_path, FakeConverse())


@pytest.mark.parametrize(
    "name", ["families_path", "neighbours_path", "neighbours_sha256", "codes_path"]
)
def test_a_manifest_that_used_a_retired_prompt_input_is_refused_by_name(tmp_path, name):
    _run(tmp_path, FakeConverse())
    _with_manifest_fields(tmp_path / "run", **{name: "x"})
    with pytest.raises(
        ValueError, match=f"was run with {name}, a prompt input this version no longer builds"
    ):
        read_manifest(tmp_path / "run")


class _PoolCaller:
    def __init__(self):
        self.stop = threading.Event()
        self.retries = 0


class _Spent:
    spent = 0.0


def test_a_worker_stopped_mid_record_ends_quietly_and_takes_no_further_record(monkeypatch, capsys):
    asked = []

    def answer_one(caller, record, path, prior):
        asked.append(record)
        raise live._Stopped()

    monkeypatch.setattr(live, "_answer_one", answer_one)
    live._answer_pending(_PoolCaller(), [("a", None, None), ("b", None, None)], 1, _Spent())

    assert asked == ["a"]
    assert capsys.readouterr().err == ""


class _InterruptedThread:
    def __init__(self, interrupts: bool) -> None:
        self._interrupts = interrupts
        self.joined = False

    def is_alive(self) -> bool:
        return not self.joined

    def join(self, timeout: float | None = None) -> None:
        if timeout is not None and self._interrupts:
            self._interrupts = False
            raise KeyboardInterrupt
        if timeout is None:
            self.joined = True


def test_an_interrupt_while_joining_stops_every_worker_and_is_re_raised():
    caller = _PoolCaller()
    threads = [_InterruptedThread(interrupts=True), _InterruptedThread(interrupts=False)]

    with pytest.raises(KeyboardInterrupt):
        live._join(threads, caller)

    assert caller.stop.is_set()
    assert [thread.joined for thread in threads] == [True, True]
