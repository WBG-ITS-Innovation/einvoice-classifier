from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy

from labeling.cli.common import _read_groups, _write_groups
from labeling.gold_pool import withhold_gold_pool
from labeling.io import _rows, read_keyed, read_routed, write_keyed
from labeling.keys import KeyedItem
from labeling.sample import stratified

if TYPE_CHECKING:
    from einvoice.intake import IntakeRules
    from labeling.gold_split import GoldSplit


def _groups_for(items: Sequence[KeyedItem], path: Path | str) -> numpy.ndarray:
    by_key = _read_groups(path)
    missing = [item.key for item in items if item.key not in by_key]
    if missing:
        raise SystemExit(
            f"--groups is missing {len(missing)} of {len(items)} keys "
            f"from --input, first {missing[0]!r}"
        )
    return numpy.asarray([by_key[item.key] for item in items], dtype=numpy.int64)


def _cmd_gold_pool(args: argparse.Namespace) -> int:
    if args.size <= 0:
        raise SystemExit(f"--size must be positive, got {args.size}")
    items = read_keyed(args.input)
    groups = _groups_for(items, args.groups)
    gold, remaining, remaining_groups = withhold_gold_pool(items, groups, args.size, args.seed)
    write_keyed(args.gold_output, gold)
    write_keyed(args.tail_output, remaining)
    _write_groups(args.groups_output, [item.key for item in remaining], remaining_groups)
    print(len(gold), len(remaining))
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    items = read_keyed(args.input)
    if args.groups is not None:
        groups = _groups_for(items, args.groups)
    else:
        groups = numpy.arange(len(items))
    picked = stratified(items, groups, args.size, args.seed)
    count = write_keyed(args.output, picked)
    print(count)
    return 0


def _agree_rows(path: Path | str, need_category: bool) -> Iterator[tuple[int, Any]]:
    try:
        for number, row in _rows(path):
            if not isinstance(row, dict) or "key" not in row:
                raise SystemExit(f"{path} line {number}: row has no 'key'")
            if need_category and "category" not in row:
                raise SystemExit(f"{path} line {number}: row has no 'category'")
            yield number, row
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _read_key_values(
    paths: Iterable[Path | str], field: str | None, unique: bool = False
) -> tuple[dict[str, Any], set[Any]]:
    values: dict[str, Any] = {}
    sources: set[Any] = set()
    for path in paths:
        seen: dict[str, int] = {}
        for _number, row in _agree_rows(path, need_category=field is not None):
            key = row["key"]
            seen[key] = seen.get(key, 0) + 1
            values[key] = row[field] if field else None
            sources.add(row.get("source"))
        repeated = {k: n for k, n in seen.items() if n > 1}
        if unique and repeated:
            first = sorted(repeated)[0]
            raise SystemExit(
                f"{path}: {sum(n - 1 for n in repeated.values())} duplicate rows over "
                f"{len(repeated)} repeated keys, first {first!r} ({repeated[first]} rows)"
            )
    return values, sources


def _split_gold_file(path: Path | str, intake: IntakeRules | None = None) -> GoldSplit:
    from labeling.gold_split import split_gold

    rows = []
    for number, row in _agree_rows(path, need_category=True):
        if "description" not in row:
            raise SystemExit(f"{path} line {number}: row has no 'description'")
        rows.append(row)
    return split_gold(rows, intake)


def _rules_line(split: GoldSplit) -> str:
    return f"{len(split.rule_checks)} gold rows answered by rules, scored separately (labeling gold-rules)"


def _cmd_gold_rules(args: argparse.Namespace) -> int:
    import json

    intake = None
    if args.intake_rules is not None:
        from einvoice.intake import IntakeRulesError, load_intake_rules
        from taxonomy.schema import load_taxonomy

        try:
            intake = load_intake_rules(args.intake_rules, taxonomy=load_taxonomy(args.taxonomy))
        except IntakeRulesError as exc:
            raise SystemExit(str(exc)) from exc
    split = _split_gold_file(args.gold, intake)
    wrong = [c for c in split.rule_checks if not c.agrees]
    print(
        f"{len(split.rule_checks)} gold rows caught by rules, {len(split.rule_checks) - len(wrong)} agree"
    )
    for check in wrong:
        print(f"{check.rule}\t{check.key}\t{check.ruled}\t{check.gold}")
    reasons = [
        c
        for c in split.rule_checks
        if c.agrees
        and c.ruled is None
        and c.ruled_reason
        and c.gold_reason
        and c.ruled_reason != c.gold_reason
    ]
    print(f"{len(reasons)} reason differences (out of scope in both, not counted as disagreements)")
    for check in reasons:
        print(f"reason\t{check.rule}\t{check.key}\t{check.ruled_reason}\t{check.gold_reason}")
    if args.json:
        report = {
            "caught": len(split.rule_checks),
            "agreeing": len(split.rule_checks) - len(wrong),
            "disagreements": [
                {
                    "rule": c.rule,
                    "key": c.key,
                    "description": c.description,
                    "ruled": c.ruled,
                    "gold": c.gold,
                }
                for c in wrong
            ],
            "reason_differences": [
                {
                    "rule": c.rule,
                    "key": c.key,
                    "description": c.description,
                    "ruled_reason": c.ruled_reason,
                    "gold_reason": c.gold_reason,
                }
                for c in reasons
            ],
        }
        Path(args.json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return 0


def _cmd_agree(args: argparse.Namespace) -> int:
    from labeling.agree_cmd import GOLD_SOURCE, run_agree

    corpus, corpus_sources = _read_key_values(args.corpus, "category")
    skipped, skipped_sources = _read_key_values(args.corpus_out_of_scope, None)
    for _number, row in _agree_rows(args.gold, need_category=True):
        if row.get("source") != GOLD_SOURCE:
            raise SystemExit(
                f"gold row {row.get('key')!r} has source {row.get('source')!r}; "
                f"a gold row must have source {GOLD_SOURCE!r}"
            )
    gold, _ = _read_key_values([args.gold], "category", unique=True)
    split = _split_gold_file(args.gold)
    model_gold = split.model_gold
    predictions, _ = _read_key_values([args.gold_predictions], "category", unique=True)
    abstained, _ = _read_key_values([args.gold_predictions_abstained], None, unique=True)
    both = sorted(set(predictions) & set(abstained))
    if both:
        raise SystemExit(
            f"{len(both)} keys appear in both {args.gold_predictions} and "
            f"{args.gold_predictions_abstained}, first {both[0]!r}"
        )
    predictions = {**predictions, **dict.fromkeys(abstained)}
    predictions = {key: value for key, value in predictions.items() if key in model_gold}
    print(_rules_line(split))
    try:
        report, passed = run_agree(
            set(corpus) | set(skipped),
            predictions,
            model_gold,
            args.min_agreement,
            corpus_sources=corpus_sources | skipped_sources,
            disjoint_gold_keys=set(gold),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(report)
    return 0 if passed else 1


def _cmd_rule_probe(args: argparse.Namespace) -> int:
    from labeling.rule_probe import probe_pattern

    result = probe_pattern(
        read_routed(args.routed),
        args.pattern,
        heaviest=args.heaviest,
        random_draw=args.random,
        seed=args.seed,
    )
    print(
        f"pattern {result.pattern!r}: {result.keys} keys ({result.key_share:.4%} of pass-through keys), "
        f"{result.raw_rows} raw rows ({result.raw_share:.4%} of pass-through raw rows)"
    )
    for item in result.sample:
        print(f"  {item.raw_count:>8}  {item.key!r:50}  {item.representative[:70]}")
    return 0


def _cmd_rule_sample(args: argparse.Namespace) -> int:
    from labeling.rule_probe import sample_rule

    result = sample_rule(
        read_routed(args.routed),
        args.rule,
        heaviest=args.heaviest,
        random_draw=args.random,
        seed=args.seed,
    )
    print(
        f"rule {result.pattern!r}: {result.keys} keys ({result.key_share:.4%} of routed keys), "
        f"{result.raw_rows} raw rows ({result.raw_share:.4%} of routed raw rows)"
    )
    for item in result.sample:
        print(f"  {item.raw_count:>8}  {item.key!r:50}  {item.representative[:70]}")
    return 0
