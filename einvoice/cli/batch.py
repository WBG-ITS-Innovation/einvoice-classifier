from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

from einvoice.cache import InMemoryCache
from einvoice.cascade import CacheMode, build_item_classifier
from einvoice.cli.common import (
    _build_tiers,
    _intake_rules,
    _normalization,
    _print_intake,
    _print_tiers,
    _refuse_the_llm_tier,
    _tier2_selection,
    _tier3_selection,
)
from einvoice.sinks import FileOutputSink
from einvoice.sources import FileDataSource
from einvoice.tiers import default_tiers
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy, validate_policy

if TYPE_CHECKING:
    from einvoice.types import ClassificationResult


def classify_batch(args: argparse.Namespace) -> int:
    _tier2_selection(args)
    _tier3_selection(args)
    if args.tier3_llm:
        _refuse_the_llm_tier("classify-batch", "pass --no-tier3 to run tiers 1 and 2 alone")
    taxonomy = load_taxonomy(args.taxonomy)

    policy = load_policy(args.policy)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))

    normalization = _normalization(args.normalization)
    tier1, tier2, tier3 = _build_tiers(args, taxonomy, normalization)
    intake_rules = _intake_rules(args, taxonomy)

    column_map = {}
    if args.description_column:
        column_map["description"] = args.description_column
    if args.value_column:
        column_map["line_value"] = args.value_column

    source = FileDataSource(args.input, column_map=column_map or None, limit=args.limit)
    cache = InMemoryCache()

    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version=taxonomy.version,
        policy=policy,
        normalization=normalization,
        cache_mode=CacheMode(args.cache_mode),
        strict_unknown_value=args.strict_unknown_value,
        tiers=default_tiers(tier1, tier2, tier3),
        intake_rules=intake_rules,
    )

    results = list(classifier.classify_many(source.fetch()))

    receipt = FileOutputSink(args.output).write(results)
    _print_tiers(tier1, tier2, tier3)
    _print_intake(intake_rules)
    _print_summary(
        results,
        cache,
        normalization_name=normalization.name,
        cache_mode=args.cache_mode,
        written=receipt.written,
        output_path=args.output,
    )
    return 0


def _print_summary(
    results: Sequence[ClassificationResult],
    cache: InMemoryCache,
    *,
    normalization_name: str,
    cache_mode: str,
    written: int,
    output_path: str,
) -> None:
    by_source = Counter(r.final_source or "none" for r in results)
    by_state = Counter(str(r.state) for r in results)
    by_band = Counter(r.thresholds.band_id if r.thresholds else "none" for r in results)

    total = len(results)
    print(f"{written} rows written to {output_path}")
    print(f"normalization: {normalization_name}   cache: {cache_mode}   entries: {len(cache)}")

    def block(title: str, counts: Counter[str]) -> None:
        print(f"\n{title}")
        for key, count in counts.most_common():
            share = f"{100 * count / total:5.1f}%" if total else "    -"
            print(f"  {key:<24} {count:>8}  {share}")

    block("by final_source", by_source)
    block("by state", by_state)
    block("by threshold band", by_band)
