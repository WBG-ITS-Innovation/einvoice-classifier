from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from einvoice.cascade import CacheMode, ItemClassifier, build_item_classifier
from einvoice.cli.common import (
    _build_tiers,
    _intake_rules,
    _normalization,
    _print_intake,
    _print_tiers,
    _refuse_the_llm_tier,
    _tier3_selection,
)
from einvoice.export import run as export_run
from einvoice.export.codebook import render_codebook
from einvoice.export.columns import RowContext, columns
from einvoice.export.engine import Engine, InProcess, Pool, Workers
from einvoice.export.inputs import (
    CORPUS,
    GOLD,
    ReadCounts,
    Record,
    Sample,
    corpus_records,
    count_records,
    file_sha256,
    gold_records,
    read_gold_halves,
)
from einvoice.export.journal import JournaledCache
from einvoice.export.run import Export, ExportJob, ExportRefused
from einvoice.export.trace import Mode
from einvoice.intake import IntakeRules
from einvoice.normalize import NormalizationConfig, behaviour_fingerprint
from einvoice.tiers import TierSpec, default_tiers
from taxonomy.schema import Taxonomy, load_taxonomy
from thresholds.schema import ThresholdPolicy, load_policy, validate_policy

COMMAND = "export predictions"


def _refuse_combinations(args: argparse.Namespace) -> None:
    if args.gold_split and not args.gold:
        raise SystemExit("--gold-split splits the gold set; pass it with --gold")
    if (args.sample_fraction is None) != (args.sample_seed is None):
        raise SystemExit("--sample-fraction and --sample-seed go together: a draw needs both")
    if args.sample_fraction is not None and args.gold:
        raise SystemExit("--sample-fraction draws from --corpus; the gold set is exported whole")


def _refuse_placeholders(args: argparse.Namespace) -> None:
    if args.stub_tiers:
        return
    if not args.tier1_model:
        raise SystemExit(
            "no tier-1 model: pass --tier1-model (or EINVOICE_TIER1_MODEL); a delivery "
            "never carries placeholder answers, and --stub-tiers is for a rehearsal"
        )
    if not args.tier3_model and not args.no_tier3:
        raise SystemExit(
            "no tier-3 model: pass --tier3-model (or EINVOICE_TIER3_MODEL), or --no-tier3 "
            "to export without tier 3; --stub-tiers is for a rehearsal"
        )


def _git(*arguments: str, cwd: Path) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603 - fixed git arguments, no shell
            ["git", *arguments],  # noqa: S607 - git is found on PATH like every other caller
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _refuse_a_tracked_destination(out: Path) -> None:
    probe = out.resolve()
    while not probe.exists():
        probe = probe.parent
    if _git("rev-parse", "--show-toplevel", cwd=probe) is None:
        return
    if _git("check-ignore", "-q", str(out.resolve()), cwd=probe) is None:
        raise SystemExit(
            f"{out} is inside a git working tree and not ignored; line text must never be "
            "committable, so write the export under data/ or outside the repository"
        )


def _code_commit() -> str | None:
    here = Path(__file__).resolve().parent
    commit = _git("rev-parse", "HEAD", cwd=here)
    if commit is None:
        return None
    dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=here)
    return f"{commit}-dirty" if dirty else commit


def recorded_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    root = _git("rev-parse", "--show-toplevel", cwd=resolved.parent)
    if root is None:
        return resolved.name
    return resolved.relative_to(Path(root).resolve()).as_posix()


def _file(path: str | None, **extra: Any) -> dict[str, Any] | None:
    if path is None:
        return None
    return {"path": recorded_path(path), "sha256": file_sha256(path), **extra}


def _parameters(
    args: argparse.Namespace,
    *,
    kind: str,
    input_path: str,
    taxonomy: Taxonomy,
    policy: ThresholdPolicy,
    normalization: NormalizationConfig,
    intake: IntakeRules | None,
    tiers: tuple[TierSpec, ...],
) -> dict[str, Any]:
    return {
        "command": COMMAND,
        "input": _file(input_path, kind=kind, records=count_records(kind, input_path, args.limit)),
        "gold_split": _file(args.gold_split),
        "sample": (
            None
            if args.sample_fraction is None
            else {"fraction": args.sample_fraction, "seed": args.sample_seed}
        ),
        "limit": args.limit,
        "mode": args.mode,
        "part_rows": args.part_rows,
        "name": args.name,
        "normalization": {
            "name": normalization.name,
            "fingerprint": behaviour_fingerprint(normalization),
        },
        "policy": _file(args.policy, version=policy.version),
        "taxonomy": _file(args.taxonomy, version=taxonomy.version),
        "intake_rules": (
            None
            if intake is None
            else _file(args.intake_rules, version=intake.version, lineage=intake.lineage)
        ),
        "tiers": {
            spec.name: {"model": spec.classifier.name, "version": spec.classifier.version}
            for spec in tiers
        },
        "cache_mode": args.cache_mode,
        "strict_unknown_value": args.strict_unknown_value,
    }


def _records(
    args: argparse.Namespace,
) -> tuple[str, str, Callable[[ReadCounts], Iterator[Record]]]:
    if args.corpus:
        sample = (
            None
            if args.sample_fraction is None
            else Sample(fraction=args.sample_fraction, seed=args.sample_seed)
        )
        return (
            CORPUS,
            args.corpus,
            partial(corpus_records, args.corpus, sample=sample, limit=args.limit),
        )
    halves = read_gold_halves(args.gold_split)
    return GOLD, args.gold, partial(gold_records, args.gold, halves=halves, limit=args.limit)


@dataclass(frozen=True)
class _Pieces:
    taxonomy: Taxonomy
    policy: ThresholdPolicy
    normalization: NormalizationConfig
    intake: IntakeRules | None
    tiers: tuple[TierSpec, ...]
    cache: JournaledCache
    mode: CacheMode
    classifier: ItemClassifier


def _pieces(args: argparse.Namespace) -> _Pieces:
    taxonomy = load_taxonomy(args.taxonomy)
    policy = load_policy(args.policy)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))
    normalization = _normalization(args.normalization)
    tier1, _, tier3 = _build_tiers(args, taxonomy, normalization)
    intake = _intake_rules(args, taxonomy)
    tiers = default_tiers(tier1, None, tier3)
    cache = JournaledCache()
    mode = CacheMode(args.cache_mode)
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version=taxonomy.version,
        policy=policy,
        normalization=normalization,
        cache_mode=mode,
        strict_unknown_value=args.strict_unknown_value,
        tiers=tiers,
        intake_rules=intake,
        chunk_size=export_run.CHUNK_ROWS,
    )
    return _Pieces(taxonomy, policy, normalization, intake, tiers, cache, mode, classifier)


def _row_context(pieces: _Pieces, run_id: str) -> RowContext:
    return RowContext(
        tiers=pieces.tiers,
        names={c.id: c.name for c in pieces.taxonomy.categories},
        normalization=pieces.normalization.name,
        intake_rules=pieces.intake.version if pieces.intake else None,
        taxonomy_version=pieces.taxonomy.version,
        cache_reads=pieces.mode.reads,
        run_id=run_id,
    )


def _engine(pieces: _Pieces, args: argparse.Namespace, run_id: str) -> Engine:
    return Engine(
        classifier=pieces.classifier,
        mode=Mode(args.mode),
        columns=columns(pieces.tiers),
        row_context=_row_context(pieces, run_id),
    )


def build_worker_engine(args: argparse.Namespace, run_id: str) -> Engine:
    return _engine(_pieces(args), args, run_id)


def _start_workers(args: argparse.Namespace, run_id: str) -> Callable[[Engine], Workers]:
    if args.workers == 1:
        return InProcess
    threads = args.worker_threads or max(1, (os.cpu_count() or 1) // args.workers)

    def start(_: Engine) -> Workers:
        return Pool(
            partial(build_worker_engine, args, run_id), workers=args.workers, threads=threads
        )

    return start


def complete_arguments(args: argparse.Namespace) -> None:
    args.no_tier2, args.tier2_index, args.embedding_model = True, None, None
    args.tier2_confidence = (0.0, 1.0)
    _tier3_selection(args)


def export_predictions_command(args: argparse.Namespace) -> int:
    _refuse_combinations(args)
    complete_arguments(args)
    if args.tier3_llm:
        _refuse_the_llm_tier(COMMAND, "pass --tier3-model for the local model, or --no-tier3")
    _refuse_placeholders(args)
    out = Path(args.out)
    _refuse_a_tracked_destination(out)

    pieces = _pieces(args)
    tier1, tier3 = (
        pieces.tiers[0].classifier,
        (pieces.tiers[1].classifier if len(pieces.tiers) > 1 else None),
    )
    _print_tiers(tier1, None, tier3)
    _print_intake(pieces.intake)

    kind, input_path, records = _records(args)
    parameters = _parameters(
        args,
        kind=kind,
        input_path=input_path,
        taxonomy=pieces.taxonomy,
        policy=pieces.policy,
        normalization=pieces.normalization,
        intake=pieces.intake,
        tiers=pieces.tiers,
    )
    run_id = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:16]
    engine = _engine(pieces, args, run_id)
    file_name = f"{args.name}.csv.gz"
    job = ExportJob(
        out=out,
        records=records,
        total_records=parameters["input"]["records"],
        classifier=pieces.classifier,
        cache=pieces.cache,
        tiers=pieces.tiers,
        mode=engine.mode,
        columns=engine.columns,
        row_context=engine.row_context,
        parameters=parameters,
        codebook=partial(
            render_codebook,
            columns=engine.columns,
            taxonomy=pieces.taxonomy,
            policy=pieces.policy,
            file_name=file_name,
            title=f"{'Gold set' if kind == GOLD else 'Consumption corpus'} predictions",
        ),
        code_commit=_code_commit(),
        name=args.name,
        part_rows=args.part_rows,
        log=partial(print, flush=True),
        start_workers=_start_workers(args, run_id),
    )
    try:
        outcome = Export(job).run()
    except ExportRefused as refusal:
        raise SystemExit(str(refusal)) from None
    print(json.dumps({k: outcome[k] for k in ("rows", "files") if k in outcome}, indent=2))
    return 0
