from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from einvoice.llm.prompt import load_descriptions, read_rule
from labeling.io import _atomic_write, _write_jsonl
from labeling.keys import KeyedItem
from labeling.ports import LabelRequest
from labeling.prompt import ARTICLES_MARKER, build_prompt
from labeling.screen import screen
from taxonomy.schema import Taxonomy

CONDITIONS = ("names", "excerpts")
RETIRED_MANIFEST_FIELDS = ("families_path", "neighbours_path", "neighbours_sha256", "codes_path")
BODY_FORMATS = ("converse", "anthropic")
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


@dataclass(frozen=True)
class Variant:
    condition: str
    record_size: int

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition {self.condition!r} is not one of {', '.join(CONDITIONS)}")
        if self.record_size <= 0:
            raise ValueError(f"record size must be positive, got {self.record_size}")


@dataclass
class RunManifest:
    run_id: str
    model_id: str
    region: str | None
    body_format: str
    variants: list[dict]
    prompt_sha256: dict[str, str]
    excerpts_path: str | None
    guidelines_version: str | None
    item_count: int
    record_count: int
    created: str
    parent_run: str | None = None
    parts: list[dict] = field(default_factory=list)
    mode: str = "batch"
    thinking: str | None = None
    rule_path: str | None = None
    provider: str = "bedrock"


def bedrock_region(manifest: RunManifest) -> str:
    if manifest.region is None:
        raise ValueError(
            f"{manifest.run_id} ran on {manifest.provider}, which has no Bedrock region; "
            f"only a Bedrock run can be submitted, collected or retried on Bedrock"
        )
    return manifest.region


def write_manifest(run_dir: Path | str, manifest: RunManifest) -> None:
    with _atomic_write(Path(run_dir) / "manifest.json", "w", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n")


def read_manifest(run_dir: Path | str) -> RunManifest:
    fields = json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))
    for name in RETIRED_MANIFEST_FIELDS:
        if fields.pop(name, None) is not None:
            raise ValueError(
                f"{run_dir} was run with {name}, a prompt input this version no longer builds"
            )
    return RunManifest(**fields)


def model_input(body_format: str, system: str, user: str, max_tokens: int) -> dict:
    if body_format == "converse":
        return {
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.0},
        }
    if body_format == "anthropic":
        return {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "system": system,
            "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}],
        }
    raise ValueError(f"body format {body_format!r} is not one of {', '.join(BODY_FORMATS)}")


def build_records(
    items: Sequence[KeyedItem],
    taxonomy: Taxonomy,
    *,
    run_id: str,
    variants: Sequence[Variant],
    descriptions: Mapping[str, Mapping[str, str] | None],
    body_format: str,
    max_tokens_per_item: int = 40,
    rule: str | None = None,
) -> tuple[list[dict], list[dict]]:
    bodies: list[dict] = []
    index: list[dict] = []
    for variant in variants:
        for number, start in enumerate(range(0, len(items), variant.record_size)):
            chunk = items[start : start + variant.record_size]
            prompt = build_prompt(
                taxonomy,
                [LabelRequest(text=i.representative) for i in chunk],
                descriptions=descriptions.get(variant.condition),
                rule=rule,
            )
            system, marker, rest = prompt.partition(ARTICLES_MARKER)
            record_id = f"{run_id}.{variant.condition}.{variant.record_size}.{number:06d}"
            bodies.append(
                {
                    "recordId": record_id,
                    "modelInput": model_input(
                        body_format, system, marker + rest, max_tokens_per_item * len(chunk) + 200
                    ),
                }
            )
            index.append(
                {
                    "recordId": record_id,
                    "condition": variant.condition,
                    "record_size": variant.record_size,
                    "keys": [i.key for i in chunk],
                    "texts": [i.representative for i in chunk],
                }
            )
    return bodies, index


def split_parts(bodies: Sequence[dict], *, min_records: int, max_records: int) -> list[list[dict]]:
    total = len(bodies)
    if total < min_records:
        raise ValueError(
            f"{total} records is below the per-job minimum of {min_records}; answer this set with "
            f"`labeling bedrock realtime` or raise its size"
        )
    count = -(-total // max_records)
    size = -(-total // count)
    return [list(bodies[i : i + size]) for i in range(0, total, size)]


def refuse_screened(items: Sequence[KeyedItem]) -> None:
    flagged = [(i.key, screen(i.representative)) for i in items]
    flagged = [(k, p) for k, p in flagged if p is not None]
    if flagged:
        raise ValueError(
            f"{len(flagged)} items match the screen, first {flagged[0][0]!r} ({flagged[0][1]}); run `labeling screen` first"
        )


def descriptions_for(
    variants: Sequence[Variant], excerpts_path: str | None
) -> dict[str, Mapping[str, str] | None]:
    descriptions: dict[str, Mapping[str, str] | None] = {}
    for variant in variants:
        if variant.condition == "excerpts":
            if excerpts_path is None:
                raise ValueError("an excerpts variant needs --excerpts")
            descriptions["excerpts"] = load_descriptions(excerpts_path)
        else:
            descriptions["names"] = None
    return descriptions


def _prompt_hashes(
    taxonomy: Taxonomy,
    descriptions: Mapping[str, Mapping[str, str] | None],
    rule: str | None = None,
) -> dict[str, str]:
    hashes = {}
    for condition, extra in descriptions.items():
        system = build_prompt(taxonomy, [], descriptions=extra, rule=rule).partition(
            ARTICLES_MARKER
        )[0]
        hashes[condition] = hashlib.sha256(system.encode("utf-8")).hexdigest()
    return hashes


def prepare(
    run_dir: Path | str,
    items: Sequence[KeyedItem],
    taxonomy: Taxonomy,
    *,
    run_id: str,
    model_id: str,
    region: str,
    variants: Sequence[Variant],
    body_format: str,
    excerpts_path: str | None,
    guidelines_version: str | None,
    min_records: int,
    max_records: int,
    parent_run: str | None = None,
    rule_path: str | None = None,
) -> RunManifest:
    run_dir = Path(run_dir)
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(
            f"run id {run_id!r} must match {RUN_ID.pattern}, so it can name a Bedrock job"
        )
    if (run_dir / "manifest.json").exists():
        raise ValueError(
            f"{run_dir} already holds a run; a run directory is written once, so pick a new one"
        )
    refuse_screened(items)
    descriptions = descriptions_for(variants, excerpts_path)
    rule = read_rule(rule_path)
    bodies, index = build_records(
        items,
        taxonomy,
        run_id=run_id,
        variants=variants,
        descriptions=descriptions,
        body_format=body_format,
        rule=rule,
    )
    parts = split_parts(bodies, min_records=min_records, max_records=max_records)
    (run_dir / "input").mkdir(parents=True, exist_ok=False)
    manifest_parts = []
    for number, part in enumerate(parts):
        name = f"part-{number:03d}.jsonl"
        _write_jsonl(run_dir / "input" / name, part)
        manifest_parts.append(
            {
                "name": name,
                "records": len(part),
                "input_uri": None,
                "output_uri": None,
                "job_arn": None,
            }
        )
    _write_jsonl(run_dir / "records.jsonl", index)
    manifest = RunManifest(
        run_id=run_id,
        model_id=model_id,
        region=region,
        body_format=body_format,
        variants=[asdict(v) for v in variants],
        prompt_sha256=_prompt_hashes(taxonomy, descriptions, rule),
        excerpts_path=excerpts_path,
        guidelines_version=guidelines_version,
        item_count=len(items),
        record_count=len(bodies),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        parent_run=parent_run,
        parts=manifest_parts,
        rule_path=rule_path,
    )
    write_manifest(run_dir, manifest)
    return manifest


def prepare_retry(
    prior_run_dir: Path | str,
    run_dir: Path | str,
    taxonomy: Taxonomy,
    *,
    run_id: str,
    min_records: int,
    max_records: int,
    variant: Variant | None = None,
) -> RunManifest:
    prior = read_manifest(prior_run_dir)
    by_variant: dict[tuple[str, int], list[KeyedItem]] = {}
    with open(Path(prior_run_dir) / "failures.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            failure = json.loads(line)
            bucket = by_variant.setdefault((failure["condition"], failure["record_size"]), [])
            bucket.extend(
                KeyedItem(key=k, representative=t, raw_count=1)
                for k, t in zip(failure["keys"], failure["texts"])
            )
    if variant is not None:
        chosen = (variant.condition, variant.record_size)
        if chosen not in by_variant:
            raise ValueError(
                f"{prior_run_dir} has no failures under {variant.condition}@{variant.record_size}"
            )
    elif not by_variant:
        raise ValueError(f"{prior_run_dir} has no failures to retry")
    elif len(by_variant) > 1:
        names = ", ".join(f"{c}@{n}" for c, n in sorted(by_variant))
        raise ValueError(
            f"{prior_run_dir} failed under {len(by_variant)} variants ({names}); pass --variant to retry one"
        )
    else:
        chosen = next(iter(by_variant))
    return prepare(
        run_dir,
        by_variant[chosen],
        taxonomy,
        run_id=run_id,
        model_id=prior.model_id,
        region=bedrock_region(prior),
        variants=[Variant(*chosen)],
        body_format=prior.body_format,
        excerpts_path=prior.excerpts_path,
        guidelines_version=prior.guidelines_version,
        min_records=min_records,
        max_records=max_records,
        parent_run=prior.run_id,
        rule_path=prior.rule_path,
    )
