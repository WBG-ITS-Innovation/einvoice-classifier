from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from einvoice import config, jobs
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.reference import PostgresAuditLog
from einvoice.cascade import CacheMode, build_item_classifier
from einvoice.cli.common import (
    _connect,
    _env_default,
    _llm_plan,
    _llm_pool_size,
    _llm_selected,
    _llm_tier,
    _lock_refusal,
    _normalization,
    _spend_store,
)
from einvoice.embeddings import PassageProbes
from einvoice.indexes import read_index
from einvoice.jobs import tier3_once
from einvoice.tiers import TierSpec
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy, validate_policy

if TYPE_CHECKING:
    from einvoice.normalize import NormalizationConfig
    from einvoice.ports import Classifier
    from einvoice.tier_evaluate import ClassifierReport
    from taxonomy.schema import Taxonomy
    from thresholds.schema import Band, ThresholdPolicy


def tier2_build_command(args: argparse.Namespace) -> int:
    from einvoice.corpus import (
        MIN_TOKENS,
        CorpusError,
        cap_per_category,
        prepare_examples,
        read_labeled_corpus,
    )
    from einvoice.embeddings import EmbeddingError, OnnxTextEncoder, read_embedding_model
    from einvoice.indexes import IndexBundleError
    from einvoice.splits import SplitError
    from einvoice.tier2_build import build_index

    if not args.embedding_model:
        raise SystemExit("tier2 build needs --embedding-model (or EINVOICE_EMBEDDING_MODEL)")
    taxonomy = load_taxonomy(args.taxonomy)
    normalization = _normalization(args.normalization)

    try:
        model = read_embedding_model(args.embedding_model)
        model.verify_artifacts()
        encoder = OnnxTextEncoder(model, threads=config.thread_count("EINVOICE_EMBEDDING_THREADS"))
        model.verify_probes(PassageProbes(encoder))

        examples = read_labeled_corpus(
            args.corpus,
            taxonomy=taxonomy,
            description_column=args.description_column,
            category_column=args.category_column,
            label_kind=args.label_kind,
        )
        examples, counts = prepare_examples(examples)
        print(
            f"corpus {counts.read} rows: dropped {counts.conflicting} under a text "
            f"carrying more than one category, {counts.short} under {MIN_TOKENS} "
            f"tokens after cleaning, {counts.duplicate} repeating a text already "
            f"kept for their category; {counts.kept} remain"
        )
        if args.max_per_category:
            examples = cap_per_category(examples, args.max_per_category, seed=args.seed)

        index = build_index(
            examples,
            out_dir=args.out,
            embedding_model=model,
            encoder=encoder,
            taxonomy=taxonomy,
            normalization=normalization,
            name=args.name,
            top_n=args.top_n,
            calibration_fraction=args.calibration_fraction,
            holdout_fraction=args.holdout_fraction,
            seed=args.seed,
        )
    except (SplitError, CorpusError, IndexBundleError, EmbeddingError) as e:
        raise SystemExit(str(e)) from None

    manifest = index.manifest
    print(f"index {manifest.version}")
    print(f"  {manifest.example_count} examples over {len(manifest.categories)} categories")
    print(f"  {len(manifest.unreachable_category_ids)} categories unreachable")
    print(
        f"  embedding {manifest.embedding_model_id}, normalization {manifest.input_normalization}"
    )
    print(
        f"  {manifest.training['categories_without_calibration_rows']} categories with no "
        f"calibration rows, {manifest.training['categories_without_holdout_rows']} with no "
        "holdout rows"
    )
    print(f"  written to {index.root}")
    print(
        "swapping an index requires a cache invalidation: "
        'einvoice cache invalidate --source-tier tier2 --reason "..."'
    )
    return 0


def tier3_build_command(args: argparse.Namespace) -> int:
    from einvoice.tier3_build import Tier3BuildError, build_tier3_model
    from einvoice.tier3_models import Tier3ModelError

    taxonomy = load_taxonomy(args.taxonomy)
    normalization = _normalization(args.normalization)

    try:
        model = build_tier3_model(
            args.export,
            out_dir=args.out,
            taxonomy=taxonomy,
            normalization=normalization,
            name=args.name,
            threads=config.tier3_threads(),
        )
    except (Tier3BuildError, Tier3ModelError) as e:
        raise SystemExit(str(e)) from None

    manifest = model.manifest
    print(f"model {manifest.version}")
    print(f"  {len(manifest.labels)} labels, {len(manifest.unreachable_category_ids)} unreachable")
    print(f"  base model {manifest.base_model_id}, normalization {manifest.input_normalization}")
    print(f"  written to {model.root}")
    print(
        "swapping a tier-3 model requires a cache invalidation: "
        'einvoice cache invalidate --source-tier tier3 --reason "..."'
    )
    return 0


def tier2_evaluate_command(args: argparse.Namespace) -> int:
    import json as _json

    from einvoice.corpus import MIN_TOKENS, CorpusError, prepare_examples, read_labeled_corpus
    from einvoice.embeddings import EmbeddingError
    from einvoice.indexes import IndexBundleError
    from einvoice.tier2 import load_tier2
    from einvoice.tier_evaluate import compare_cascade, evaluate_index

    if not args.embedding_model:
        raise SystemExit("tier2 evaluate needs --embedding-model (or EINVOICE_EMBEDDING_MODEL)")
    taxonomy = load_taxonomy(args.taxonomy)
    normalization = _normalization(args.normalization)
    policy = load_policy(args.policy) if args.policy else None

    try:
        tier2 = load_tier2(
            args.index,
            args.embedding_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=config.thread_count("EINVOICE_EMBEDDING_THREADS"),
        )

        if args.corpus:
            examples, counts = prepare_examples(
                read_labeled_corpus(
                    args.corpus,
                    taxonomy=taxonomy,
                    description_column=args.description_column,
                    category_column=args.category_column,
                    label_kind=args.label_kind,
                )
            )
            print(
                f"corpus {counts.read} rows: dropped {counts.conflicting} under a text "
                f"carrying more than one category, {counts.short} under {MIN_TOKENS} "
                f"tokens after cleaning, {counts.duplicate} repeating a text already "
                f"kept for their category; {counts.kept} remain"
            )
            rows = [
                {"normalized": normalization.apply(e.description), "category": e.category}
                for e in examples
            ]
            source = args.corpus
        else:
            rows = read_index(args.index).holdout_rows()
            source = "the index's own held-out slice"
    except (CorpusError, IndexBundleError, EmbeddingError) as e:
        raise SystemExit(str(e)) from None

    report = evaluate_index(tier2, rows, policy=policy)
    payload = {"index": report.to_dict(), "rows": len(rows), "source": source}

    print(f"index {report.version} on {len(rows)} rows from {source}")
    print(f"  accuracy {report.accuracy:.4f}  macro F1 {report.macro_f1:.4f}")
    print(f"  answered {report.answered}/{report.evaluated}")
    print(f"  Brier {report.brier:.4f}  ECE {report.ece:.4f}")
    for point in report.operating_points:
        print(
            f"  band {point['band_id']:<16} tau2 {point['tau2']:.2f}  "
            f"precision {point['precision']:.4f}  coverage {point['coverage']:.4f}"
        )

    if args.tier1_model:
        from einvoice.tier1 import load_tier1

        tier1 = load_tier1(
            args.tier1_model, taxonomy_version=taxonomy.version, normalization=normalization
        )
        band = policy.by_id()[policy.unknown_value_band] if policy else None
        tau1 = band.tau1 if band else 0.70
        tau2 = band.tau2 if band else 0.50
        cascade = compare_cascade(tier1, tier2, rows, tau1=tau1, tau2=tau2)
        payload["cascade"] = cascade.to_dict()
        payload["cascade"]["band_id"] = band.band_id if band else None

        print(f"cascade at band {band.band_id if band else 'default'} (tau1 {tau1}, tau2 {tau2})")
        print(f"  tier 1 alone         {cascade.tier1_only}")
        print(f"  tier 1 and tier 2    {cascade.tier1_and_tier2}")
        print(
            f"  escalated {cascade.escalated}, recovered {cascade.recovered}, "
            f"of which correct {cascade.recovered_correct}"
        )

    if args.json:
        Path(args.json).write_text(_json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"report written to {args.json}")
    return 0


def _print_stages(stages: list[dict[str, Any]]) -> None:
    for stage in stages:
        print(
            f"  {stage['name']:<6} received {stage['received']:>6}  "
            f"accepted {stage['accepted']:>6} (correct {stage['accepted_correct']:>6})  "
            f"coverage {stage['coverage']:.4f}  precision {stage['precision']:.4f}"
        )


def _refuse_tier3_evaluate(args: argparse.Namespace) -> None:
    if config.get("EINVOICE_TIER3_LLM_PROVIDER"):
        raise SystemExit(
            "tier3 evaluate cannot measure the LLM tier EINVOICE_TIER3_LLM_PROVIDER selects: "
            "its monthly spend cap is held in the database, which evaluate never opens; unset "
            "EINVOICE_TIER3_LLM_PROVIDER to evaluate the --model artifact"
        )
    if args.tier2_index and not args.tier1_model:
        raise SystemExit(
            "--tier2-index needs --tier1-model: tier 2 never runs without tier 1 ahead of it"
        )
    if args.tier2_index and not args.embedding_model:
        raise SystemExit("--tier2-index needs --embedding-model (or EINVOICE_EMBEDDING_MODEL)")


def _unknown_value_band(policy: ThresholdPolicy | None) -> Band | None:
    return policy.by_id()[policy.unknown_value_band] if policy else None


def _tier3_rows(
    args: argparse.Namespace,
    taxonomy: Taxonomy,
    normalization: NormalizationConfig,
    uncategorised: list[str] | None,
) -> tuple[list[dict[str, Any]], str]:
    from einvoice.corpus import prepare_examples, read_labeled_corpus
    from einvoice.tier3_models import read_tier3_model

    if not args.corpus:
        return read_tier3_model(args.model).holdout_rows(), "the model's own held-out slice"
    examples, counts = prepare_examples(
        read_labeled_corpus(
            args.corpus,
            taxonomy=taxonomy,
            description_column=args.description_column,
            category_column=args.category_column,
            label_kind=args.label_kind,
            uncategorised=uncategorised,
        ),
        min_tokens=args.min_tokens,
    )
    print(
        f"corpus {counts.read} rows: dropped {counts.conflicting} under a text "
        f"carrying more than one category, {counts.short} under {args.min_tokens} "
        f"tokens after cleaning, {counts.duplicate} repeating a text already "
        f"kept for their category; {counts.kept} remain"
    )
    rows = [
        {"normalized": normalization.apply(e.description), "category": e.category} for e in examples
    ]
    return rows, args.corpus


def _print_tier3_report(
    report: ClassifierReport, rows: int, source: str, uncategorised: dict[str, Any] | None
) -> None:
    print(f"model {report.version} on {rows} rows from {source}")
    print(f"  accuracy {report.accuracy:.4f}  macro F1 {report.macro_f1:.4f}")
    print(f"  answered {report.answered}/{report.evaluated}")
    print(f"  Brier {report.brier:.4f}  ECE {report.ece:.4f}")
    for point in report.operating_points:
        print(
            f"  band {point['band_id']:<16} tau3 {point['tau3']:.2f}  "
            f"precision {point['precision']:.4f}  coverage {point['coverage']:.4f}"
        )
    if uncategorised:
        print(
            f"  uncategorised {uncategorised['answered']}/{uncategorised['rows']} answered at "
            f"tau3 {uncategorised['tau3']:.2f}, each one a wrong answer the cache would keep"
        )


def _tier3_cascade(
    args: argparse.Namespace,
    tier3: Classifier,
    rows: list[dict[str, Any]],
    *,
    taxonomy: Taxonomy,
    normalization: NormalizationConfig,
    threads: int | None,
    band: Band | None,
) -> dict[str, Any]:
    from einvoice.tier1 import load_tier1
    from einvoice.tier_evaluate import compare_tiers

    tier1 = load_tier1(
        args.tier1_model, taxonomy_version=taxonomy.version, normalization=normalization
    )
    tau1 = band.tau1 if band else 0.70
    tau3 = band.tau3 if band else 0.50
    stages: list[tuple[str, object, float]] = [("tier1", tier1, tau1)]
    if args.tier2_index:
        from einvoice.tier2 import load_tier2

        tier2 = load_tier2(
            args.tier2_index,
            args.embedding_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=threads,
        )
        tau2 = band.tau2 if band else 0.50
        stages.append(("tier2", tier2, tau2))
        thresholds = f"(tau1 {tau1}, tau2 {tau2}, tau3 {tau3})"
    else:
        thresholds = f"(tau1 {tau1}, tau3 {tau3}), tier 2 not included"
    stages.append(("tier3", tier3, tau3))
    staged = compare_tiers(stages, rows)
    cascade = staged.to_dict()
    cascade["band_id"] = band.band_id if band else None

    print(f"cascade at band {band.band_id if band else 'default'} {thresholds}")
    _print_stages(staged.stages)
    return cascade


def tier3_evaluate_command(args: argparse.Namespace) -> int:
    import json as _json

    from einvoice.corpus import CorpusError
    from einvoice.embeddings import EmbeddingError
    from einvoice.tier3 import load_tier3
    from einvoice.tier3_models import Tier3ModelError
    from einvoice.tier_evaluate import evaluate_classifier

    _refuse_tier3_evaluate(args)
    taxonomy = load_taxonomy(args.taxonomy)
    normalization = _normalization(args.normalization)
    policy = load_policy(args.policy) if args.policy else None

    try:
        tier3 = load_tier3(
            args.model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=config.tier3_threads(),
        )
        uncategorised: list[str] | None = [] if args.allow_uncategorised else None
        rows, source = _tier3_rows(args, taxonomy, normalization, uncategorised)
    except (CorpusError, Tier3ModelError, EmbeddingError, ValueError) as e:
        raise SystemExit(str(e)) from None

    report = evaluate_classifier(tier3, rows, policy=policy, threshold_name="tau3")
    payload: dict[str, Any] = {"tier3": report.to_dict(), "rows": len(rows), "source": source}
    if uncategorised:
        band = _unknown_value_band(policy)
        tau3 = band.tau3 if band else 0.50
        answers = tier3.classify_batch([(normalization.apply(text), {}) for text in uncategorised])
        confident = sum(1 for p in answers if p and p[0].confidence >= tau3)
        payload["uncategorised"] = {"rows": len(uncategorised), "tau3": tau3, "answered": confident}

    _print_tier3_report(report, len(rows), source, payload.get("uncategorised"))
    if args.tier1_model:
        payload["cascade"] = _tier3_cascade(
            args,
            tier3,
            rows,
            taxonomy=taxonomy,
            normalization=normalization,
            threads=config.thread_count("EINVOICE_EMBEDDING_THREADS"),
            band=_unknown_value_band(policy),
        )

    if args.json:
        Path(args.json).write_text(_json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"report written to {args.json}")
    return 0


def tier3_run_command(args: argparse.Namespace) -> int:
    if args.tier3_model is None:
        args.tier3_model = _env_default("EINVOICE_TIER3_MODEL")
    llm = _llm_selected(args.tier3_model)
    if not args.tier3_model and not llm:
        raise SystemExit(
            "tier3 run needs --tier3-model (or EINVOICE_TIER3_MODEL), or the LLM tier "
            "EINVOICE_TIER3_LLM_PROVIDER selects: draining the queue with the placeholder "
            "classifier finishes every item under a version no model produced"
        )

    taxonomy = load_taxonomy(args.taxonomy)

    policy = load_policy(args.policy)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))

    normalization = _normalization(args.normalization)

    llm_plan = _llm_plan() if llm else None
    if llm_plan is None:
        from einvoice.tier3 import load_tier3

        tier3: Classifier = load_tier3(
            args.tier3_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=config.tier3_threads(),
        )

    with _connect(args.dsn, max_size=_llm_pool_size(llm_plan, 3)) as p:
        if llm_plan is not None:
            tier3 = _llm_tier(llm_plan, taxonomy, _spend_store(p))
        store = PostgresItemStore(p, normalization=normalization)
        cache = PostgresCache(p)
        audit = PostgresAuditLog(p)
        metrics = PostgresMetricsStore(p)

        classifier = build_item_classifier(
            cache=cache,
            taxonomy_version=taxonomy.version,
            policy=policy,
            normalization=normalization,
            cache_mode=CacheMode(args.cache_mode),
            strict_unknown_value=args.strict_unknown_value,
            tiers=(
                TierSpec(
                    name="tier3", classifier=tier3, threshold="tau3", receives_candidates=True
                ),
            ),
        )

        try:
            with PostgresLockService(p).acquire_shared(
                jobs.TAXONOMY_LOCK, timeout=args.lock_timeout
            ):
                report = tier3_once(
                    store,
                    cache,
                    classifier,
                    limit=args.limit,
                    batch_size=args.batch_size,
                    deadline=args.deadline_seconds,
                    audit=audit,
                    metrics=metrics,
                    claim_refresh_seconds=jobs.CLAIM_REFRESH_SECONDS,
                )
        except TimeoutError:
            _lock_refusal(jobs.TAXONOMY_LOCK, args.lock_timeout, "a taxonomy promotion holds it")

    print(f"tier 3: {tier3.name} {tier3.version}")
    print(f"processed {report.processed}")
    for state, count in sorted(report.by_state.items()):
        print(f"  {state:<24} {count}")
    if report.remaining is not None:
        print(f"awaiting tier 3: {report.remaining}")
    print(f"batches {report.batches}")
    print(f"exit reason: {report.exit_reason}")
    if report.unavailable is not None:
        print(f"tier 3 unavailable: {report.unavailable}", file=sys.stderr)
        return 1
    return 0
