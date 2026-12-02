from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from labeling.cli.common import _read_groups
from labeling.io import _rows, _write_jsonl, read_keyed

if TYPE_CHECKING:
    from labeling.batch_records import Variant


def _parse_variant(spec: str) -> Variant:
    from labeling.batch_records import Variant

    condition, _, size = spec.partition("@")
    try:
        return Variant(condition, int(size))
    except ValueError as exc:
        raise SystemExit(f"--variant {spec!r}: {exc}") from exc


def _cmd_bedrock_prepare(args: argparse.Namespace) -> int:
    from labeling.batch_records import prepare
    from taxonomy.schema import load_taxonomy

    if args.retry_from:
        from labeling.batch_records import prepare_retry

        if args.variant and len(args.variant) > 1:
            raise SystemExit("--retry-from takes at most one --variant")
        try:
            manifest = prepare_retry(
                args.retry_from,
                args.run_dir,
                load_taxonomy(args.taxonomy),
                run_id=args.run_id,
                min_records=args.min_records,
                max_records=args.max_records,
                variant=_parse_variant(args.variant[0]) if args.variant else None,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"{manifest.run_id}: retry of {manifest.parent_run}, {manifest.item_count} items, {manifest.record_count} records"
        )
        return 0
    if not (args.items and args.model_id and args.region and args.variant):
        raise SystemExit(
            "--items, --model-id, --region and --variant are required unless --retry-from is given"
        )
    try:
        manifest = prepare(
            args.run_dir,
            read_keyed(args.items),
            load_taxonomy(args.taxonomy),
            run_id=args.run_id,
            model_id=args.model_id,
            region=args.region,
            variants=[_parse_variant(v) for v in args.variant],
            body_format=args.body_format,
            excerpts_path=args.excerpts,
            guidelines_version=args.guidelines_version,
            min_records=args.min_records,
            max_records=args.max_records,
            rule_path=args.rule,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"{manifest.run_id}: {manifest.item_count} items, {manifest.record_count} records, {len(manifest.parts)} parts"
    )
    return 0


def _region_of(run_dir: str) -> str:
    from labeling.batch_records import bedrock_region, read_manifest

    try:
        return bedrock_region(read_manifest(run_dir))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _aws_clients(region: str) -> tuple[Any, Any]:
    import boto3

    return boto3.client("bedrock", region_name=region), boto3.client("s3", region_name=region)


def _cmd_bedrock_submit(args: argparse.Namespace) -> int:
    from labeling.batch_jobs import submit

    bedrock, s3 = _aws_clients(_region_of(args.run_dir))
    try:
        arns = submit(
            args.run_dir,
            bedrock=bedrock,
            s3=s3,
            bucket=args.bucket,
            prefix=args.prefix,
            role_arn=args.role_arn,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for arn in arns:
        print(arn)
    return 0


def _cmd_bedrock_status(args: argparse.Namespace) -> int:
    from labeling.batch_jobs import status

    bedrock, _s3 = _aws_clients(_region_of(args.run_dir))
    for name, state in status(args.run_dir, bedrock=bedrock):
        print(f"{name} {state}")
    return 0


def _cmd_bedrock_collect(args: argparse.Namespace) -> int:
    import json

    from labeling.batch_collect import collect
    from taxonomy.schema import load_taxonomy

    bedrock, s3 = _aws_clients(_region_of(args.run_dir))
    try:
        report = collect(
            args.run_dir, bedrock=bedrock, s3=s3, taxonomy=load_taxonomy(args.taxonomy)
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, indent=2))
    return 0


def _cmd_bedrock_realtime(args: argparse.Namespace) -> int:
    import boto3

    from einvoice.llm.prompt import load_descriptions
    from labeling.backends.bedrock import BedrockLabeller
    from labeling.batch_collect import realtime
    from labeling.batch_records import read_manifest
    from taxonomy.schema import load_taxonomy

    manifest = read_manifest(args.run_dir)
    taxonomy = load_taxonomy(args.taxonomy)
    client = boto3.client("bedrock-runtime", region_name=_region_of(args.run_dir))

    def labeller_for(condition: str) -> BedrockLabeller:
        extra = load_descriptions(manifest.excerpts_path) if condition == "excerpts" else None  # type: ignore[arg-type]
        return BedrockLabeller(manifest.model_id, taxonomy, client, descriptions=extra)

    answered, unanswered = realtime(args.run_dir, labeller_for)
    print(f"answered {answered} unanswered {unanswered}")
    return 0


def _bedrock_runtime(region: str, connections: int = 10) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(read_timeout=300, max_pool_connections=max(10, connections)),
    )


def _cmd_bedrock_live(args: argparse.Namespace) -> int:
    from labeling.aws_bedrock import BedrockProvider
    from labeling.cli.live import run_live_command
    from labeling.live import RetryCount

    waits = RetryCount()
    try:
        provider = BedrockProvider(
            _bedrock_runtime(args.region, args.workers),
            args.model_id,
            thinking=args.thinking,
            sleep=waits,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return run_live_command(args, provider, region=args.region, waits=waits)


def _cmd_bedrock_merge(args: argparse.Namespace) -> int:
    from labeling.batch_collect import merge

    try:
        rows = merge(args.run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    _write_jsonl(Path(args.run[0]) / "merged.jsonl", rows)
    print(f"{len(rows)} items, {sum(r['unanswered'] for r in rows)} unanswered")
    return 0


def _cmd_bedrock_to_corpus(args: argparse.Namespace) -> int:
    from labeling.batch_collect import to_corpus
    from taxonomy.schema import load_taxonomy

    merged = [row for _n, row in _rows(Path(args.run_dir) / "merged.jsonl")]
    counts = to_corpus(
        merged,
        condition=args.condition,
        record_size=args.record_size,
        groups=_read_groups(args.groups) if args.groups else None,
        taxonomy=load_taxonomy(args.taxonomy),
        corpus_path=args.corpus_output,
        out_of_scope_path=args.out_of_scope_output,
    )
    print("categorised {} out_of_scope {} unanswered {}".format(*counts))
    return 0


BEDROCK_HANDLERS = {
    "prepare": _cmd_bedrock_prepare,
    "submit": _cmd_bedrock_submit,
    "status": _cmd_bedrock_status,
    "collect": _cmd_bedrock_collect,
    "realtime": _cmd_bedrock_realtime,
    "live": _cmd_bedrock_live,
    "merge": _cmd_bedrock_merge,
    "to-corpus": _cmd_bedrock_to_corpus,
}


def _cmd_bedrock(args: argparse.Namespace) -> int:
    return BEDROCK_HANDLERS[args.bedrock_command](args)
