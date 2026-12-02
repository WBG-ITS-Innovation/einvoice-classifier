from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from einvoice.llm.prompt import read_rule, strip_fence
from einvoice.llm.provider import REJECTED, LlmProvider, ProviderUnavailable
from einvoice.llm.spend import EFFORTS, MAX_TOKENS_PER_ITEM, REPLY_OVERHEAD_TOKENS, THINKING_TOKENS
from labeling.batch_collect import merge, reason_kind
from labeling.batch_records import (
    RUN_ID,
    RunManifest,
    Variant,
    _prompt_hashes,
    descriptions_for,
    read_manifest,
    refuse_screened,
    write_manifest,
)
from labeling.io import _atomic_write, _rows, _write_jsonl
from labeling.keys import KeyedItem
from labeling.ports import LabellerError, LabelRequest
from labeling.prompt import ARTICLES_MARKER, build_prompt, parse_answers
from labeling.spend import BudgetExceeded, Prices, SpendLedger, worst_case
from taxonomy.schema import Taxonomy

PROGRESS_EVERY = 100
BODY_FORMATS = {"bedrock": "converse", "foundry": "messages"}


class RetryCount:
    def __init__(self, sleep: Callable[[float], None] = time.sleep):
        self._sleep = sleep
        self._lock = threading.Lock()
        self.count = 0

    def __call__(self, seconds: float) -> None:
        with self._lock:
            self.count += 1
        self._sleep(seconds)


def _records(items: Sequence[KeyedItem], run_id: str, variants: Sequence[Variant]) -> list[dict]:
    records = []
    for variant in variants:
        for number, start in enumerate(range(0, len(items), variant.record_size)):
            chunk = items[start : start + variant.record_size]
            record = {
                "recordId": f"{run_id}.{variant.condition}.{variant.record_size}.{number:06d}",
                "condition": variant.condition,
                "record_size": variant.record_size,
                "keys": [i.key for i in chunk],
                "texts": [i.representative for i in chunk],
            }
            records.append(record)
    return records


def _open_run(run_dir: Path, manifest: RunManifest, records: list[dict]) -> None:
    if not (run_dir / "manifest.json").exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(run_dir / "records.jsonl", records)
        write_manifest(run_dir, manifest)
        return
    existing = asdict(read_manifest(run_dir))
    wanted = asdict(manifest)
    existing.pop("created")
    wanted.pop("created")
    on_disk = [row for _n, row in _rows(run_dir / "records.jsonl")]
    if existing != wanted or on_disk != records:
        changed = sorted(k for k in wanted if existing.get(k) != wanted[k]) or ["the items"]
        raise ValueError(
            f"{run_dir} holds a run with a different configuration ({', '.join(changed)}); "
            f"a rerun resumes only the identical run, so pick a new run directory"
        )


class _Prompts:
    def __init__(self, taxonomy: Taxonomy, descriptions, rule: str | None):
        self._taxonomy = taxonomy
        self._descriptions = descriptions
        self._rule = rule

    def render(self, condition: str, requests: Sequence[LabelRequest]) -> str:
        return build_prompt(
            self._taxonomy,
            requests,
            descriptions=self._descriptions.get(condition),
            rule=self._rule,
        )

    def system(self, condition: str) -> str:
        return self.render(condition, []).partition(ARTICLES_MARKER)[0]

    def parse(self, condition: str, body: str, expected: int) -> list[tuple]:
        return [(answer, {}) for answer in parse_answers(body, self._taxonomy, expected)]


class _Stopped(Exception): ...


class _Caller:
    def __init__(
        self,
        *,
        provider: LlmProvider,
        prompts: _Prompts,
        run_id,
        thinking: str | None,
        thinking_tokens,
        prices: Prices,
        ledger: SpendLedger,
        systems: Mapping[str, str],
        waits: RetryCount | None,
    ):
        self._provider = provider
        self._prompts = prompts
        self._run_id = run_id
        self._extra_tokens = thinking_tokens if thinking not in (None, "off") else 0
        self._prices = prices
        self._ledger = ledger
        self._systems = systems
        self._waits = waits
        self.stop = threading.Event()

    @property
    def retries(self) -> int:
        return self._waits.count if self._waits is not None else 0

    def ask(self, condition: str, record_id: str, texts: Sequence[str], usage_rows: list[dict]):
        requests = [LabelRequest(text=t) for t in texts]
        prompt = self._prompts.render(condition, requests)
        system, marker, rest = prompt.partition(ARTICLES_MARKER)
        if system != self._systems[condition]:
            raise ValueError(
                "the prompt's leading block varies with its items, which would defeat the prompt cache"
            )
        user = marker + rest
        max_tokens = MAX_TOKENS_PER_ITEM * len(texts) + REPLY_OVERHEAD_TOKENS + self._extra_tokens
        if self.stop.is_set():
            raise _Stopped()
        reserved = worst_case(self._prices, system=system, user=user, max_tokens=max_tokens)
        self._ledger.reserve(reserved)
        try:
            reply = self._provider.complete(system, user, max_tokens=max_tokens)
        except ProviderUnavailable as unavailable:
            if unavailable.uncertain_attempts:
                self._ledger.settle(
                    self._run_id,
                    reserved_usd=reserved,
                    cost_usd=unavailable.uncertain_attempts * reserved,
                )
            else:
                self._ledger.release(reserved)
            raise
        except BaseException:
            self._ledger.release(reserved)
            raise
        cost = self._prices.cost(reply.usage) + reply.uncertain_attempts * reserved
        self._ledger.settle(self._run_id, reserved_usd=reserved, cost_usd=cost)
        row = {
            "recordId": record_id,
            "condition": condition,
            "items": len(texts),
            **asdict(reply.usage),
            "stop_reason": reply.stop_reason,
            "cost_usd": cost,
        }
        if reply.uncertain_attempts:
            row["uncertain_attempts"] = reply.uncertain_attempts
        usage_rows.append(row)
        if reply.stop_reason in ("refusal", REJECTED):
            return None, (reply.stop_reason, "")
        if reply.stop_reason == "max_tokens":
            return None, ("truncated", f"stopped at maxTokens {max_tokens}")
        body, fenced = strip_fence(reply.text)
        try:
            return self._prompts.parse(condition, body, len(texts)), fenced
        except LabellerError as error:
            return None, (reason_kind(str(error)), str(error))


def _answer_record(caller: _Caller, record: dict, part: dict) -> None:
    condition = record["condition"]

    def answer_row(record_id, key, text, parsed):
        answer, extra = parsed
        return {
            "key": key,
            "description": text,
            "condition": condition,
            "record_size": record["record_size"],
            "recordId": record_id,
            "category": answer.category,
            "abstained": answer.abstained,
            **extra,
        }

    parsed, extra = caller.ask(condition, record["recordId"], record["texts"], part["usage"])
    if parsed is not None:
        part["fenced"] += int(extra)
        part["answers"] = [
            answer_row(record["recordId"], k, t, a)
            for k, t, a in zip(record["keys"], record["texts"], parsed)
        ]
        return
    part["chunk_failure"] = {"reason": extra[0], "detail": extra[1]}
    if len(record["keys"]) == 1:
        part["unanswered"] = [
            {
                "key": record["keys"][0],
                "text": record["texts"][0],
                "reason": extra[0],
                "detail": extra[1],
            }
        ]
        return
    for number, (key, text) in enumerate(zip(record["keys"], record["texts"])):
        record_id = f"{record['recordId']}.single{number:03d}"
        part["fallback_calls"] += 1
        parsed, extra = caller.ask(condition, record_id, [text], part["usage"])
        if parsed is None:
            part["unanswered"].append(
                {"key": key, "text": text, "reason": extra[0], "detail": extra[1]}
            )
        else:
            part["fenced"] += int(extra)
            part["answers"].append(answer_row(record_id, key, text, parsed[0]))


def _write_part(path: Path, part: dict) -> None:
    with _atomic_write(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(part, ensure_ascii=False) + "\n")


def _assemble(run_dir: Path, records: list[dict], stopped: str | None) -> dict:
    answers, failures, usage = [], [], []
    shape: dict[str, dict] = defaultdict(
        lambda: {
            "records": 0,
            "attempted_records": 0,
            "answered_records": 0,
            "items": 0,
            "answered_items": 0,
            "unanswered_items": 0,
            "fenced": 0,
            "calls": 0,
            "fallback_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "cost_usd": 0.0,
            "failures": Counter(),
        }
    )
    for record in records:
        stats = shape[f"{record['condition']}@{record['record_size']}"]
        stats["records"] += 1
        stats["items"] += len(record["keys"])
        path = run_dir / "calls" / f"{record['recordId']}.json"
        if not path.exists():
            continue
        part = json.loads(path.read_text(encoding="utf-8"))
        answers.extend(part["answers"])
        usage.extend(part["usage"])
        stats["answered_items"] += len(part["answers"])
        stats["fenced"] += part["fenced"]
        stats["fallback_calls"] += part["fallback_calls"]
        for row in part["usage"]:
            stats["calls"] += 1
            for name in (
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "cost_usd",
            ):
                stats[name] += row[name]
        if not part["complete"]:
            continue
        stats["attempted_records"] += 1
        if part["chunk_failure"] is None:
            stats["answered_records"] += 1
        else:
            stats["failures"][part["chunk_failure"]["reason"]] += 1
        stats["unanswered_items"] += len(part["unanswered"])
        by_reason: dict[str, list[dict]] = defaultdict(list)
        for item in part["unanswered"]:
            by_reason[item["reason"]].append(item)
        for reason, group in by_reason.items():
            failures.append(
                {
                    "recordId": record["recordId"],
                    "condition": record["condition"],
                    "record_size": record["record_size"],
                    "keys": [i["key"] for i in group],
                    "texts": [i["text"] for i in group],
                    "reason": reason,
                    "detail": group[0]["detail"],
                }
            )
    report = {
        variant: {**stats, "failures": dict(stats["failures"])} for variant, stats in shape.items()
    }
    report["_stopped"] = stopped
    report["_spent_usd"] = sum(row["cost_usd"] for row in usage)
    _write_jsonl(run_dir / "answers.jsonl", answers)
    _write_jsonl(run_dir / "failures.jsonl", failures)
    _write_jsonl(run_dir / "usage.jsonl", usage)
    _write_jsonl(run_dir / "merged.jsonl", merge([run_dir]))
    with _atomic_write(run_dir / "shape.json", "w", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report


def run_live(
    run_dir: Path | str,
    items: Sequence[KeyedItem],
    taxonomy: Taxonomy,
    *,
    provider: LlmProvider,
    run_id: str,
    region: str | None,
    variants: Sequence[Variant],
    excerpts_path: str | None,
    guidelines_version: str | None,
    thinking: str | None,
    prices: Prices,
    ledger: SpendLedger,
    thinking_tokens: int = THINKING_TOKENS,
    workers: int = 1,
    rule_path: str | None = None,
    waits: RetryCount | None = None,
) -> dict:
    run_dir = Path(run_dir)
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"run id {run_id!r} must match {RUN_ID.pattern}")
    if thinking is not None and thinking not in EFFORTS:
        raise ValueError(f"thinking {thinking!r} is not one of {', '.join(EFFORTS)}")
    refuse_screened(items)
    descriptions = descriptions_for(variants, excerpts_path)
    rule = read_rule(rule_path)
    prompts = _Prompts(taxonomy, descriptions, rule)
    systems = {condition: prompts.system(condition) for condition in descriptions}
    prompt_hashes = _prompt_hashes(taxonomy, descriptions, rule)
    records = _records(items, run_id, variants)
    manifest = RunManifest(
        run_id=run_id,
        model_id=provider.model,
        region=region,
        body_format=BODY_FORMATS.get(provider.name, provider.name),
        variants=[asdict(v) for v in variants],
        prompt_sha256=prompt_hashes,
        excerpts_path=excerpts_path,
        guidelines_version=guidelines_version,
        item_count=len(items),
        record_count=len(records),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        mode="live",
        thinking=thinking,
        rule_path=rule_path,
        provider=provider.name,
    )
    _open_run(run_dir, manifest, records)
    calls_dir = run_dir / "calls"
    calls_dir.mkdir(exist_ok=True)
    caller = _Caller(
        provider=provider,
        prompts=prompts,
        run_id=run_id,
        thinking=thinking,
        thinking_tokens=thinking_tokens,
        prices=prices,
        ledger=ledger,
        systems=systems,
        waits=waits,
    )
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    pending = []
    for record in records:
        path = calls_dir / f"{record['recordId']}.json"
        prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if prior is None or not prior["complete"]:
            pending.append((record, path, prior))
    stopped = None
    try:
        _answer_pending(caller, pending, workers, ledger)
    except BudgetExceeded as exc:
        stopped = str(exc)
    finally:
        report = _assemble(run_dir, records, stopped)
    return report


def _answer_one(caller: _Caller, record: dict, path: Path, prior: dict | None) -> None:
    part = {
        "recordId": record["recordId"],
        "complete": False,
        "chunk_failure": None,
        "fenced": 0,
        "fallback_calls": 0,
        "answers": [],
        "unanswered": [],
        "usage": prior["usage"] if prior is not None else [],
    }
    try:
        _answer_record(caller, record, part)
    finally:
        if part["usage"]:
            _write_part(path, part)
    part["complete"] = True
    _write_part(path, part)


class _Pool:
    def __init__(self, caller: _Caller, pending: list, ledger: SpendLedger):
        self._caller = caller
        self._pending = pending
        self._ledger = ledger
        self._queue = iter(pending)
        self._lock = threading.Lock()
        self.errors: list[BaseException] = []
        self._done = 0
        self._started = time.monotonic()

    def work(self) -> None:
        while not self._caller.stop.is_set():
            with self._lock:
                job = next(self._queue, None)
            if job is None:
                return
            try:
                _answer_one(self._caller, *job)
            except _Stopped:
                return
            except BaseException as exc:  # noqa: BLE001 - handed to the main thread, which raises it
                with self._lock:
                    self.errors.append(exc)
                self._caller.stop.set()
                return
            self._count_one()

    def _count_one(self) -> None:
        with self._lock:
            self._done += 1
            count = self._done
        if count % PROGRESS_EVERY == 0 or count == len(self._pending):
            minutes = (time.monotonic() - self._started) / 60
            print(
                f"{count}/{len(self._pending)} records, {count / minutes:.0f}/min, ${self._ledger.spent:.4f} spent, "
                f"{self._caller.retries} retries",
                file=sys.stderr,
                flush=True,
            )


def _join(threads: list[threading.Thread], caller: _Caller) -> None:
    try:
        for thread in threads:
            while thread.is_alive():
                thread.join(timeout=1.0)
    except KeyboardInterrupt:
        caller.stop.set()
        for thread in threads:
            thread.join()
        raise


def _answer_pending(caller: _Caller, pending: list, workers: int, ledger: SpendLedger) -> None:
    pool = _Pool(caller, pending, ledger)
    threads = [threading.Thread(target=pool.work, daemon=True) for _ in range(workers)]
    for thread in threads:
        thread.start()
    _join(threads, caller)
    if pool.errors:
        raise pool.errors[0]
