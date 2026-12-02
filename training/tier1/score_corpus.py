from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy

from einvoice.bundles import read_bundle
from einvoice.normalize import get_normalization, is_numeric_only
from einvoice.tier1 import Tier1BundleClassifier, load_tier1
from preprocessor.canonical import iter_items
from preprocessor.tier1_cleaning import clean_text
from profiles.pack import current_pack
from thresholds.schema import load_policy
from training.tier1.train import gates_intake, intake_gate

DEFAULT_CHUNK = 20_000
PROGRESS_EVERY = 1_000_000
COVERAGE_GRID = (0.0, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
BUCKETS = ("0 (no answer)", "1 token", "2 tokens", "3-4 tokens", "5-7 tokens", "8+ tokens")
CSV_HEADER = [
    "row_id",
    "description",
    "preprocessed_text",
    "top_category",
    "top_confidence",
    "threshold_band_id",
    "admitted",
    "final_category",
]
EXAMPLE_REFUSALS = 8
TOP_CATEGORIES_IN_STATS = 15
TOP_CATEGORIES_IN_ANALYSIS = 20


def read_lines(path: Path | str) -> list[str]:
    return list(iter_items(path))


def unknown_value_band(policy):
    return policy.by_id()[policy.unknown_value_band]


def score_rows(
    classifier: Tier1BundleClassifier, descriptions: list[str], tau1: float
) -> list[dict]:
    normalization = get_normalization(classifier.input_normalization)
    gated = gates_intake(normalization)
    normalized = [normalization.apply(d) for d in descriptions]
    rows = [
        {
            "description": description,
            "preprocessed_text": clean_text(text),
            "top_category": None,
            "top_confidence": None,
            "admitted": False,
            "reason": "numeric_short_circuit",
        }
        for description, text in zip(descriptions, normalized)
    ]

    wanted = []
    for i, text in enumerate(normalized):
        if is_numeric_only(text):
            continue
        if gated and intake_gate(descriptions[i], text) == "template":
            rows[i]["reason"] = "intake_template"
            continue
        wanted.append(i)
    answers = classifier.classify_batch([(normalized[i], {}) for i in wanted])
    for i, answer in zip(wanted, answers):
        if not answer:
            rows[i]["reason"] = "tier1_declined"
            continue
        top = answer[0]
        rows[i].update(
            top_category=top.category,
            top_confidence=top.confidence,
            admitted=top.confidence >= tau1,
            reason="answered",
        )
    return rows


_worker_classifier: Tier1BundleClassifier | None = None
_worker_tau1 = 0.0


def _init_worker(bundle: str, tau1: float) -> None:
    global _worker_classifier, _worker_tau1
    _worker_classifier = load_tier1(bundle, verify_parity=False)
    _worker_tau1 = tau1


def _score_chunk(descriptions: list[str]) -> list[dict]:
    return score_rows(_worker_classifier, descriptions, _worker_tau1)


def _bucket(token_count: int) -> str:
    if token_count == 0:
        return BUCKETS[0]
    if token_count <= 2:
        return BUCKETS[token_count]
    if token_count <= 4:
        return BUCKETS[3]
    return BUCKETS[4] if token_count <= 7 else BUCKETS[5]


class _Accumulator:
    def __init__(self, tau1: float):
        self.tau1 = tau1
        self.rows = 0
        self.reasons: Counter = Counter()
        self.admitted = 0
        self.confidences: list[numpy.ndarray] = []
        self.buckets = {b: {"rows": 0, "answered": 0, "conf": 0.0, "admitted": 0} for b in BUCKETS}
        self.categories: dict[str, dict] = {}

    def add(self, chunk: list[dict]) -> None:
        confidences = []
        for row in chunk:
            self.rows += 1
            self.reasons[row["reason"]] += 1
            bucket = self.buckets[_bucket(len(row["preprocessed_text"].split()))]
            bucket["rows"] += 1
            if row["admitted"]:
                self.admitted += 1
                bucket["admitted"] += 1
            if row["top_category"] is None:
                continue
            confidence = row["top_confidence"]
            confidences.append(confidence)
            bucket["answered"] += 1
            bucket["conf"] += confidence
            cat = self.categories.setdefault(
                row["top_category"], {"rows": 0, "conf": 0.0, "admitted": 0, "refusals": []}
            )
            cat["rows"] += 1
            cat["conf"] += confidence
            if row["admitted"]:
                cat["admitted"] += 1
            elif len(cat["refusals"]) < EXAMPLE_REFUSALS:
                cat["refusals"].append(
                    {"description": row["description"], "confidence": round(confidence, 4)}
                )
        self.confidences.append(numpy.asarray(confidences, dtype=numpy.float64))

    def confidence_array(self) -> numpy.ndarray:
        return (
            numpy.concatenate(self.confidences)
            if self.confidences
            else numpy.zeros(0, numpy.float64)
        )

    def top_categories(self, limit: int) -> list[tuple[str, dict]]:
        return sorted(self.categories.items(), key=lambda kv: (-kv[1]["rows"], kv[0]))[:limit]


def _csv_row(row_id: int, row: dict, band_id: str) -> list:
    confidence = "" if row["top_confidence"] is None else "{:.6f}".format(row["top_confidence"])
    category = row["top_category"] or ""
    return [
        row_id,
        row["description"],
        row["preprocessed_text"],
        category,
        confidence,
        band_id,
        1 if row["admitted"] else 0,
        category if row["admitted"] else "",
    ]


def _stats(
    acc: _Accumulator,
    corpus: str,
    bundle: str,
    band_id: str,
    seconds: float,
    *,
    normalization: str = "conservative",
) -> dict:
    confidences = acc.confidence_array()
    answered = int(confidences.size)
    total = acc.rows
    if answered:
        deciles = {f"p{p}": float(numpy.percentile(confidences, p)) for p in range(10, 100, 10)}
        mean, median = (
            float(confidences.mean(dtype=numpy.float64)),
            float(numpy.percentile(confidences, 50)),
        )
    else:
        deciles, mean, median = {f"p{p}": None for p in range(10, 100, 10)}, None, None
    curve = {}
    for point in COVERAGE_GRID:
        count = total if point == 0.0 else int((confidences >= point).sum())
        curve[f"{point:.2f}"] = {"coverage": count / total if total else 0.0, "rows": count}
    without = {
        "numeric_short_circuit": acc.reasons["numeric_short_circuit"],
        "tier1_declined": acc.reasons["tier1_declined"],
    }
    gated = gates_intake(get_normalization(normalization))
    if gated:
        without["intake_template"] = acc.reasons["intake_template"]
    stats = {
        "corpus": corpus,
        "bundle": bundle,
        "rows": total,
        "rows_with_a_prediction": answered,
        "rows_without_a_prediction": without,
        "threshold_band": band_id,
        "tau1": acc.tau1,
        "admitted": acc.admitted,
        "confidence_over_answered_rows": {"mean": mean, "median": median, "deciles": deciles},
        "coverage_curve": curve,
        "top_predicted_categories": [
            {"category": name, "rows": c["rows"], "share": c["rows"] / total}
            for name, c in acc.top_categories(TOP_CATEGORIES_IN_STATS)
        ],
        "seconds": round(seconds, 1),
    }
    if gated:
        stats["input_normalization"] = normalization
    return stats


def _analysis(acc: _Accumulator) -> dict:
    total = acc.rows
    by_token_count = []
    for name in BUCKETS:
        b = acc.buckets[name]
        by_token_count.append(
            {
                "bucket": name,
                "rows": b["rows"],
                "share": b["rows"] / total if total else 0.0,
                "mean_confidence": b["conf"] / b["answered"] if b["answered"] else None,
                "admitted": b["admitted"],
                "coverage": b["admitted"] / b["rows"] if b["rows"] else 0.0,
            }
        )
    by_category = [
        {
            "category": name,
            "rows": c["rows"],
            "share": c["rows"] / total,
            "mean_confidence": c["conf"] / c["rows"],
            "admitted": c["admitted"],
            "admitted_share_of_its_rows": c["admitted"] / c["rows"],
            "example_refusals": c["refusals"],
        }
        for name, c in acc.top_categories(TOP_CATEGORIES_IN_ANALYSIS)
    ]
    return {"rows": total, "by_token_count": by_token_count, "by_category": by_category}


def _reservoir(size: int, count: int) -> list[int]:
    rng = random.Random(0)
    kept: list[int] = []
    for row_id in range(count):
        if len(kept) < size:
            kept.append(row_id)
        else:
            slot = rng.randint(0, row_id)
            if slot < size:
                kept[slot] = row_id
    return sorted(kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score a one-description-per-line corpus with a tier-1 bundle."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--sample", type=int, default=50_000)
    parser.add_argument("--policy", default=str(current_pack().thresholds))
    args = parser.parse_args(argv)

    started = time.time()
    policy = load_policy(args.policy)
    band = unknown_value_band(policy)
    tau1 = band.tau1
    manifest = read_bundle(args.bundle).manifest
    load_tier1(
        args.bundle,
        taxonomy_version=manifest.taxonomy_version,
        normalization=get_normalization(manifest.input_normalization),
    )

    lines = read_lines(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acc = _Accumulator(tau1)
    chunks = (lines[i : i + args.chunk] for i in range(0, len(lines), args.chunk))
    next_report = PROGRESS_EVERY

    context = multiprocessing.get_context("spawn")
    with (
        open(out / "items-scored.csv", "w", encoding="utf-8", newline="") as handle,
        context.Pool(args.workers, _init_worker, (str(args.bundle), tau1)) as pool,
    ):
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for chunk in pool.imap(_score_chunk, chunks):
            first = acc.rows
            writer.writerows(_csv_row(first + i, row, band.band_id) for i, row in enumerate(chunk))
            acc.add(chunk)
            while acc.rows >= next_report:
                rate = acc.rows / max(time.time() - started, 1e-9)
                print(f"{acc.rows:>14,} rows {rate:>10,.0f}/s", flush=True)
                next_report += PROGRESS_EVERY

    seconds = time.time() - started
    stats = _stats(
        acc,
        Path(args.input).name,
        str(args.bundle),
        band.band_id,
        seconds,
        normalization=manifest.input_normalization,
    )
    (out / "stats-items.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "analysis-items.json").write_text(json.dumps(_analysis(acc), indent=2), encoding="utf-8")
    with open(out / "sample.jsonl", "w", encoding="utf-8") as handle:
        for row_id in _reservoir(args.sample, len(lines)):
            handle.write(
                json.dumps(
                    {
                        "invoice_id": f"items-{row_id:09d}",
                        "line_no": row_id,
                        "description": lines[row_id],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    confidence = stats["confidence_over_answered_rows"]
    share = 100 * acc.admitted / acc.rows if acc.rows else 0.0
    print(f"rows {acc.rows:,} in {seconds:.0f}s ({acc.rows / max(seconds, 1e-9):,.0f}/s)")
    print(
        f"answered {stats['rows_with_a_prediction']:,}  unanswered {stats['rows_without_a_prediction']}"
    )
    print(f"admitted at tau1 {tau1}: {acc.admitted:,} ({share:.1f}%)")
    print(f"mean confidence {confidence['mean']}  median {confidence['median']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
