from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy

from einvoice.bundles import read_bundle
from einvoice.evaluation import precision_coverage_curve
from einvoice.normalize import get_normalization
from einvoice.tier1 import load_tier1
from einvoice.tier_evaluate import DECLINED, evaluate_classifier
from einvoice.tier_evaluate import _answers as _tier_answers
from profiles.pack import current_pack
from training.tier1.train import intake_gate

GOLD_SOURCE = "hitl_review"
PROVISIONAL_SOURCE = "llm_consensus"
OUT_OF_SCOPE_REASONS = ("not_goods_or_services", "insufficient_information", "unknown")
TARGETS = (0.85, 0.90)
GRID = numpy.round(numpy.arange(0.0, 1.0001, 0.01), 2)


def read_gold(path: Path | str, *, provisional: bool = False) -> list[dict]:
    expected = PROVISIONAL_SOURCE if provisional else GOLD_SOURCE
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            source = row.get("source")
            if source == PROVISIONAL_SOURCE and not provisional:
                raise ValueError(
                    f"{path} line {number}: source {source!r} is provisional; "
                    f"pass --provisional to score against it"
                )
            if source != expected:
                raise ValueError(f"{path} line {number}: source {source!r} is not {expected!r}")
            rows.append(
                {
                    "key": row["key"],
                    "description": row["description"],
                    "category": row["category"],
                    "reason": row.get("reason"),
                }
            )
    return rows


def coverage_at_precision(y_true, y_pred, confidence, target: float) -> tuple[float, float | None]:
    best: tuple[float, float | None] = (0.0, None)
    for threshold, precision, coverage in precision_coverage_curve(
        y_true, y_pred, confidence, thresholds=GRID
    ):
        if (
            coverage > 0
            and precision >= target
            and (
                coverage > best[0]
                or (coverage == best[0] and (best[1] is None or threshold > best[1]))
            )
        ):
            best = (coverage, threshold)
    return best


def weights_for(
    rows: Sequence[dict], allocation: dict, size: int, strata: Mapping[str, str | None]
) -> numpy.ndarray:
    if allocation.get("mode") == "uniform":
        raise ValueError(
            "this is a uniform draw's report, not an allocation: its gold set is read as drawn, "
            "without --allocation and --strata"
        )
    draw = allocation["sizes"].get(str(size))
    if draw is None:
        raise ValueError(f"allocation has no draw of size {size}")
    if len(rows) > size:
        raise ValueError(
            f"gold has {len(rows)} rows but the allocation's draw of {size} held {size}; the allocation is from another draw"
        )
    row_strata = []
    for row in rows:
        stratum = strata.get(row["key"])
        if stratum is None:
            raise ValueError(f"gold key {row['key']!r} has no stratum")
        if not draw["strata"][stratum]["quota"]:
            raise ValueError(
                f"gold key {row['key']!r} is in stratum {stratum!r}, which the allocation gave no slot"
            )
        row_strata.append(stratum)
    for stratum, count in sorted(Counter(row_strata).items()):
        quota = draw["strata"][stratum]["quota"]
        if count > quota:
            raise ValueError(
                f"gold has {count} rows in stratum {stratum!r}, more than the allocation's quota of {quota}; "
                f"the allocation is from another draw"
            )
    return numpy.asarray(
        [draw["strata"][s]["available"] / draw["strata"][s]["quota"] for s in row_strata],
        dtype=float,
    )


def weighted_coverage_at_precision(
    y_true, y_pred, confidence, weights, target: float
) -> tuple[float, float | None]:
    correct = numpy.asarray(y_pred) == numpy.asarray(y_true)
    total = float(weights.sum())
    best: tuple[float, float | None] = (0.0, None)
    for threshold in GRID:
        answered = confidence >= threshold
        covered = float(weights[answered].sum())
        if covered == 0:
            continue
        precision = float(weights[answered & correct].sum()) / covered
        coverage = covered / total
        if precision >= target and (
            coverage > best[0] or (coverage == best[0] and (best[1] is None or threshold > best[1]))
        ):
            best = (coverage, float(threshold))
    return best


def _per_category(rows, answers) -> dict:
    hits, called, support = defaultdict(int), defaultdict(int), defaultdict(int)
    for row, (category, _confidence) in zip(rows, answers):
        support[row["category"]] += 1
        if category != DECLINED:
            called[category] += 1
            if category == row["category"]:
                hits[category] += 1
    return {
        c: {
            "precision": hits[c] / called[c] if called[c] else 0.0,
            "recall": hits[c] / support[c] if support[c] else 0.0,
            "support": support[c],
        }
        for c in sorted(set(called) | set(support))
    }


def _out_of_scope(classifier, rows: Sequence[dict], standard: dict | None) -> dict:
    accepted = 0 if standard is not None else None
    tally = {
        reason: {"rows": 0, "accepted_at_standard_tau1": accepted}
        for reason in OUT_OF_SCOPE_REASONS
    }
    answers = _tier_answers(classifier, rows) if rows else []
    for row, (_category, confidence) in zip(rows, answers):
        entry = tally[row["reason"] if row.get("reason") in tally else "unknown"]
        entry["rows"] += 1
        if standard is not None and confidence >= standard["tau1"]:
            entry["accepted_at_standard_tau1"] += 1
    return tally


def evaluate_bundle(
    bundle_path,
    rows: Sequence[dict],
    *,
    policy,
    taxonomy,
    reference_precision: float | None,
    weights=None,
) -> dict:
    normalization = get_normalization(read_bundle(bundle_path).manifest.input_normalization)
    classifier = load_tier1(
        bundle_path, taxonomy_version=taxonomy.version, normalization=normalization
    )
    rows = [{**row, "normalized": normalization.apply(row["description"])} for row in rows]
    gated = numpy.asarray(
        [intake_gate(row["description"], row["normalized"]) is not None for row in rows], dtype=bool
    )
    in_scope = numpy.asarray([row["category"] is not None for row in rows], dtype=bool)
    out_of_scope = [row for row, g, i in zip(rows, gated, in_scope) if not g and not i]
    scored = ~gated & in_scope
    if weights is not None:
        weights = weights[scored]
    rows = [row for row, keep in zip(rows, scored) if keep]
    report = evaluate_classifier(classifier, rows, policy=policy, threshold_name="tau1")
    answers = _tier_answers(classifier, rows)
    y_true = numpy.asarray([row["category"] for row in rows])
    y_pred = numpy.asarray([category for category, _ in answers])
    confidence = numpy.asarray([score for _, score in answers], dtype=float)
    at_precision = {}
    for target in TARGETS:
        coverage, threshold = coverage_at_precision(y_true, y_pred, confidence, target)
        at_precision[f"{target:.2f}"] = {"coverage": coverage, "threshold": threshold}
    if reference_precision is not None:
        coverage, threshold = coverage_at_precision(y_true, y_pred, confidence, reference_precision)
        at_precision["reference"] = {
            "precision": reference_precision,
            "coverage": coverage,
            "threshold": threshold,
        }
    standard = next(
        (p for p in report.operating_points if p["band_id"] == policy.unknown_value_band), None
    )
    standard_precision = standard["precision"] if standard and standard["coverage"] > 0 else None
    extra = {
        "rule_answered": int(gated.sum()),
        "out_of_scope": _out_of_scope(classifier, out_of_scope, standard),
        "rows": [
            {
                "key": row["key"],
                "category": row["category"],
                "predicted": str(category),
                "confidence": float(score),
            }
            for row, (category, score) in zip(rows, answers)
        ],
    }
    if weights is not None:
        reweighted = {
            "accuracy": float(weights[y_pred == y_true].sum() / weights.sum()),
            "coverage_at_precision": {},
        }
        for target in TARGETS:
            coverage, threshold = weighted_coverage_at_precision(
                y_true, y_pred, confidence, weights, target
            )
            reweighted["coverage_at_precision"][f"{target:.2f}"] = {
                "coverage": coverage,
                "threshold": threshold,
            }
        if reference_precision is not None:
            coverage, threshold = weighted_coverage_at_precision(
                y_true, y_pred, confidence, weights, reference_precision
            )
            reweighted["coverage_at_precision"]["reference"] = {
                "precision": reference_precision,
                "coverage": coverage,
                "threshold": threshold,
            }
        extra["reweighted"] = reweighted
    return {
        "version": report.version,
        "evaluated": report.evaluated,
        "answered": report.answered,
        "accuracy": report.accuracy,
        "macro_f1": report.macro_f1,
        "brier": report.brier,
        "ece": report.ece,
        "curve": report.curve,
        "operating_points": report.operating_points,
        "precision_at_standard_tau1": standard_precision,
        "coverage_at_standard_tau1": standard["coverage"] if standard else None,
        "coverage_at_precision": at_precision,
        "per_category": _per_category(rows, answers),
        **extra,
    }


def main(argv=None) -> int:
    from taxonomy.schema import load_taxonomy
    from thresholds.schema import load_policy

    parser = argparse.ArgumentParser(prog="python -m training.tier1.evaluate_gold")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--policy", default=str(current_pack().thresholds))
    parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    parser.add_argument(
        "--reference-bundle",
        default=None,
        help="point 0; its precision at the standard band's tau1 is the equal-precision target",
    )
    parser.add_argument("--point", default=None, help="a label for the curve table")
    parser.add_argument(
        "--allocation",
        default=None,
        help="the gold draw's -allocation.json, for the pool-mix reading",
    )
    parser.add_argument("--allocation-size", type=int, default=2000)
    parser.add_argument(
        "--strata", default=None, help="strata.jsonl over the pool the gold set was drawn from"
    )
    parser.add_argument(
        "--provisional",
        action="store_true",
        help=f"score a {PROVISIONAL_SOURCE} set instead of hand-reviewed gold; the report says so",
    )
    parser.add_argument("--json", required=True)
    args = parser.parse_args(argv)

    taxonomy, policy = load_taxonomy(args.taxonomy), load_policy(args.policy)
    rows = read_gold(args.gold, provisional=args.provisional)
    weights = None
    if (args.allocation is None) != (args.strata is None):
        raise SystemExit("--allocation and --strata go together")
    if args.allocation:
        from labeling.strata import read_strata

        allocation = json.loads(Path(args.allocation).read_text(encoding="utf-8"))
        try:
            weights = weights_for(rows, allocation, args.allocation_size, read_strata(args.strata))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    reference_precision = None
    if args.reference_bundle:
        reference = evaluate_bundle(
            args.reference_bundle, rows, policy=policy, taxonomy=taxonomy, reference_precision=None
        )
        reference_precision = reference["precision_at_standard_tau1"]
        if reference_precision is None:
            raise ValueError(
                f"--reference-bundle {args.reference_bundle} has no precision at the standard band's "
                f"tau1 (band {policy.unknown_value_band!r} either is missing from its operating points "
                f"or reached zero coverage on this gold set): no equal-precision target can be computed"
            )
    report = evaluate_bundle(
        args.bundle,
        rows,
        policy=policy,
        taxonomy=taxonomy,
        reference_precision=reference_precision,
        weights=weights,
    )
    report["point"] = args.point
    report["provisional"] = args.provisional
    report["gold_source"] = PROVISIONAL_SOURCE if args.provisional else GOLD_SOURCE
    training = read_bundle(args.bundle).manifest.training
    report["invoice_rows"] = training.get("invoice_rows", 0)
    report["invoice_sources"] = training.get("invoice_sources", {})
    Path(args.json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    head = report["coverage_at_precision"]
    print(
        ("PROVISIONAL " if args.provisional else "")
        + f"{report['version']}: evaluated {report['evaluated']} (answered before tier 1 {report['rule_answered']}, "
        f"out of scope {sum(v['rows'] for v in report['out_of_scope'].values())}) "
        f"accuracy {report['accuracy']:.3f} coverage@0.85 {head['0.85']['coverage']:.3f} "
        f"coverage@0.90 {head['0.90']['coverage']:.3f}"
        + (
            f" coverage@reference {head['reference']['coverage']:.3f}"
            if "reference" in head
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
