from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from einvoice.llm.prompt import strip_fence
from labeling.batch_records import read_manifest
from labeling.io import _atomic_write, _rows, _write_jsonl
from labeling.ports import Labeller, LabellerError
from labeling.prompt import parse_answers
from taxonomy.schema import Taxonomy

TERMINAL = frozenset({"Completed", "PartiallyCompleted", "Failed", "Stopped", "Expired"})

_REASONS = (
    ("is not a JSON object", "not_json"),
    ("'answers' is not a list", "not_json"),
    ("is not an object with integer item and code", "bad_entry"),
    ("items were asked", "item_out_of_range"),
    ("twice", "duplicate_item"),
    ("no category with source_code", "unknown_code"),
    ("it must answer every item", "wrong_count"),
)


def reason_kind(message: str) -> str:
    for fragment, kind in _REASONS:
        if fragment in message:
            return kind
    return "other"


def response_text(model_output: dict) -> tuple[str, int, int]:
    if "output" in model_output:
        blocks = model_output["output"]["message"]["content"]
        usage = model_output.get("usage", {})
        tokens = (usage.get("inputTokens", 0), usage.get("outputTokens", 0))
    else:
        blocks = model_output.get("content", [])
        usage = model_output.get("usage", {})
        tokens = (usage.get("input_tokens", 0), usage.get("output_tokens", 0))
    text = "".join(block["text"] for block in blocks if isinstance(block.get("text"), str))
    return text, tokens[0], tokens[1]


def _download_outputs(run_dir: Path, part: dict, s3) -> list[Path]:
    location = urlparse(part["output_uri"])
    bucket, prefix = location.netloc, location.path.lstrip("/")
    target = run_dir / "output" / part["name"].removesuffix(".jsonl")
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for entry in page.get("Contents", []):
            if not entry["Key"].endswith(".jsonl.out"):
                continue
            final = target / Path(entry["Key"]).name
            partial = final.with_name(final.name + ".partial")
            try:
                s3.download_file(bucket, entry["Key"], str(partial))
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            os.replace(partial, final)
            paths.append(final)
    return paths


def _finished_jobs(manifest, bedrock) -> dict[str, str]:
    finished: dict[str, str] = {}
    for part in manifest.parts:
        if not part["job_arn"]:
            raise ValueError(
                f"{part['name']} was never submitted; run `labeling bedrock submit` first"
            )
        state = bedrock.get_model_invocation_job(jobIdentifier=part["job_arn"])["status"]
        if state not in TERMINAL:
            raise ValueError(f"{part['name']} is {state}; collect needs every job finished")
        finished[part["name"]] = state
    return finished


def _downloaded_outputs(run_dir: Path, manifest, s3) -> tuple[dict[str, dict], int]:
    outputs: dict[str, dict] = {}
    unattributed = 0
    for part in manifest.parts:
        for path in _download_outputs(run_dir, part, s3):
            for _number, row in _rows(path):
                if not isinstance(row, dict) or not isinstance(row.get("recordId"), str):
                    unattributed += 1
                    continue
                outputs[row["recordId"]] = row
    return outputs, unattributed


def _new_stats() -> dict:
    return {
        "records": 0,
        "answered_records": 0,
        "items": 0,
        "answered_items": 0,
        "fenced": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "failures": Counter(),
    }


def _fail(stats: dict, failures: list[dict], record: dict, reason: str, detail: str = "") -> None:
    stats["failures"][reason] += 1
    failures.append(
        {
            "recordId": record["recordId"],
            "condition": record["condition"],
            "record_size": record["record_size"],
            "keys": record["keys"],
            "texts": record["texts"],
            "reason": reason,
            "detail": detail,
        }
    )


def _read_record(
    record: dict, row: dict | None, stats: dict, taxonomy: Taxonomy
) -> tuple[list | None, str, str]:
    if row is None:
        return None, "missing", ""
    if "modelOutput" not in row:
        return None, "error", json.dumps(row.get("error", {}), ensure_ascii=False)
    try:
        text, tokens_in, tokens_out = response_text(row["modelOutput"])
    except (KeyError, TypeError, AttributeError) as error:
        return None, "bad_output", f"{type(error).__name__}: {error}"
    stats["input_tokens"] += tokens_in
    stats["output_tokens"] += tokens_out
    body, fenced = strip_fence(text)
    stats["fenced"] += int(fenced)
    try:
        parsed = parse_answers(body, taxonomy, expected=len(record["keys"]))
    except LabellerError as error:
        return None, reason_kind(str(error)), str(error)
    return parsed, "", ""


def _answer_rows(record: dict, parsed: list) -> list[dict]:
    return [
        {
            "key": key,
            "description": text_,
            "condition": record["condition"],
            "record_size": record["record_size"],
            "recordId": record["recordId"],
            "category": answer.category,
            "abstained": answer.abstained,
        }
        for key, text_, answer in zip(record["keys"], record["texts"], parsed)
    ]


def collect(run_dir: Path | str, *, bedrock, s3, taxonomy: Taxonomy) -> dict:
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)
    finished = _finished_jobs(manifest, bedrock)
    outputs, unattributed = _downloaded_outputs(run_dir, manifest, s3)

    answers: list[dict] = []
    failures: list[dict] = []
    shape: dict[str, dict] = defaultdict(_new_stats)
    for _number, record in _rows(run_dir / "records.jsonl"):
        stats = shape[f"{record['condition']}@{record['record_size']}"]
        stats["records"] += 1
        stats["items"] += len(record["keys"])
        parsed, reason, detail = _read_record(
            record, outputs.get(record["recordId"]), stats, taxonomy
        )
        if parsed is None:
            _fail(stats, failures, record, reason, detail)
            continue
        stats["answered_records"] += 1
        stats["answered_items"] += len(parsed)
        answers.extend(_answer_rows(record, parsed))

    report = {
        variant: {**stats, "failures": dict(stats["failures"])} for variant, stats in shape.items()
    }
    report["_jobs"] = finished
    report["_unattributed"] = unattributed
    _write_jsonl(run_dir / "answers.jsonl", answers)
    _write_jsonl(run_dir / "failures.jsonl", failures)
    with _atomic_write(run_dir / "shape.json", "w", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report


def realtime(run_dir: Path | str, labeller_for: Callable[[str], Labeller]) -> tuple[int, int]:
    from labeling.ports import LabelRequest

    run_dir = Path(run_dir)
    rows = []
    answered = unanswered = 0
    labellers: dict[str, object] = {}
    for _number, failure in _rows(run_dir / "failures.jsonl"):
        if failure["condition"] not in labellers:
            labellers[failure["condition"]] = labeller_for(failure["condition"])
        labeller = labellers[failure["condition"]]
        for key, text in zip(failure["keys"], failure["texts"]):
            base = {
                "key": key,
                "description": text,
                "condition": failure["condition"],
                "record_size": failure["record_size"],
                "recordId": f"realtime:{failure['recordId']}",
            }
            try:
                (answer,) = labeller.label_batch([LabelRequest(text=text)])
            except LabellerError:
                rows.append({**base, "category": None, "abstained": False, "unanswered": True})
                unanswered += 1
                continue
            rows.append(
                {
                    **base,
                    "category": answer.category,
                    "abstained": answer.abstained,
                    "unanswered": False,
                }
            )
            answered += 1
    _write_jsonl(run_dir / "realtime-answers.jsonl", rows)
    return answered, unanswered


def _universe(run_dir: Path) -> dict[tuple[str, int, str], str]:
    universe: dict[tuple[str, int, str], str] = {}
    for _number, record in _rows(run_dir / "records.jsonl"):
        for key, text in zip(record["keys"], record["texts"]):
            universe[(record["condition"], record["record_size"], key)] = text
    return universe


def _answered_rows(run_dir: Path):
    for name in ("answers.jsonl", "realtime-answers.jsonl"):
        path = run_dir / name
        if not path.exists():
            continue
        for _number, row in _rows(path):
            if not row.get("unanswered"):
                yield row


def _unanswered(slot: tuple[str, int, str], text: str) -> dict:
    condition, record_size, key = slot
    return {
        "key": key,
        "description": text,
        "condition": condition,
        "record_size": record_size,
        "recordId": None,
        "category": None,
        "abstained": False,
        "unanswered": True,
        "run_id": None,
    }


def merge(run_dirs) -> list[dict]:
    run_dirs = [Path(d) for d in run_dirs]
    universe = _universe(run_dirs[0])
    merged: dict[tuple[str, int, str], dict] = {}
    for run_dir in run_dirs:
        run_id = read_manifest(run_dir).run_id
        for row in _answered_rows(run_dir):
            slot = (row["condition"], row["record_size"], row["key"])
            if slot not in universe:
                raise ValueError(
                    f"key {row['key']!r} under {row['condition']}@{row['record_size']} is not in {run_dirs[0]}"
                )
            if slot in merged:
                raise ValueError(
                    f"key {row['key']!r} under {row['condition']}@{row['record_size']} is answered twice"
                )
            merged[slot] = {**row, "run_id": run_id, "unanswered": False}
    return [merged.get(slot) or _unanswered(slot, text) for slot, text in universe.items()]


def to_corpus(
    merged,
    *,
    condition: str,
    record_size: int,
    groups,
    taxonomy: Taxonomy,
    corpus_path,
    out_of_scope_path,
) -> tuple[int, int, int]:
    from labeling.corpus_out import LLM_LABEL_SOURCE, Labeled, write_corpus, write_out_of_scope

    labeled, out_of_scope, unanswered = [], [], 0
    for row in merged:
        if row["condition"] != condition or row["record_size"] != record_size:
            continue
        if row["unanswered"]:
            unanswered += 1
        elif row["abstained"]:
            out_of_scope.append(
                Labeled(
                    row["key"],
                    row["description"],
                    None,
                    LLM_LABEL_SOURCE,
                    out_of_scope=True,
                    reason="llm-abstain",
                )
            )
        else:
            labeled.append(
                Labeled(
                    row["key"],
                    row["description"],
                    row["category"],
                    LLM_LABEL_SOURCE,
                    group=None if groups is None else groups.get(row["key"]),
                )
            )
    write_corpus(corpus_path, labeled, taxonomy=taxonomy)
    write_out_of_scope(out_of_scope_path, out_of_scope)
    return len(labeled), len(out_of_scope), unanswered
