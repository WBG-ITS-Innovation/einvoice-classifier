from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from functools import cache
from multiprocessing import Pool, cpu_count

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from einvoice.intake import IntakeRules, load_intake_rules, pack_intake_rules
from preprocessor import canonical
from preprocessor.tier1_cleaning import clean_text
from profiles.pack import current_pack
from taxonomy.schema import load_taxonomy

STATUS_TIER1 = "TO_TIER1"
STATUS_TEMPLATE = "FILTERED_TEMPLATE"
STATUS_NUMERIC = "UNCLASSIFIABLE_NUMERIC"
STATUS_EMPTY = "UNCLASSIFIABLE_EMPTY"
STATUSES = (STATUS_TIER1, STATUS_TEMPLATE, STATUS_NUMERIC, STATUS_EMPTY)

_RE_NO_LETTERS = re.compile(r"^[\W\d_]*$")
_STAGES = ("L1", "L2", "L3b")


@cache
def _rules() -> IntakeRules:
    return load_intake_rules(pack_intake_rules(), taxonomy=load_taxonomy(current_pack().taxonomy))


def route(raw: str) -> tuple[str | None, str, str, tuple[bool, bool, bool]]:
    clean = (False, False, False)
    if not raw.strip():
        return "empty", STATUS_EMPTY, "", clean
    family = canonical.classify_family(raw)
    if family == "numeric_only" or _RE_NO_LETTERS.match(raw):
        return "numeric_only", STATUS_NUMERIC, "", clean
    template = None if family in canonical.IDENTIFIED_GOODS else _rules().match(raw)
    if template is not None:
        family = template.rule
    text = canonical.IDENTIFIED_GOODS[family](raw) if family in canonical.IDENTIFIED_GOODS else raw
    l1 = canonical.l1(text)
    if not l1:
        return family, STATUS_EMPTY, "", clean
    if template is not None:
        return family, STATUS_TEMPLATE, "", clean
    l2 = canonical.l2_template(l1)
    if not l2:
        return family, STATUS_EMPTY, "", clean
    l3 = canonical.l3b_measures(l2)
    fails = (
        canonical.l1(l1) != l1,
        canonical.l2_template(l2) != l2,
        canonical.l3b_measures(l3) != l3,
    )
    if l3 != canonical.canonical(raw):
        raise AssertionError(f"canonical() disagrees with the staged path for {raw!r}")
    return family, STATUS_TIER1, l3, fails


def _process(batch: list[str]):
    families, statuses, canonicals = [], [], []
    fails = Counter()
    for raw in batch:
        family, status, canon, stage_fails = route(raw)
        families.append(family)
        statuses.append(status)
        canonicals.append(canon)
        for stage, failed in zip(_STAGES, stage_fails):
            fails[stage] += failed
    return (
        pa.array(families, pa.string()),
        pa.array(statuses, pa.string()),
        pa.array(canonicals, pa.string()),
        fails,
    )


def _batches(path, limit, size):
    batch = []
    for raw in canonical.iter_items(path, limit=limit):
        batch.append(raw)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def _map(fn, batches, workers):
    workers = workers or max(cpu_count() - 2, 1)
    if workers == 1:
        yield from map(fn, batches)
        return
    with Pool(workers) as pool:
        yield from pool.imap(fn, batches, chunksize=1)


def measure(path, limit=None, workers=None, batch_size=100_000):
    raw_chunks, fam, stat, canon = [], [], [], []
    fails = Counter()

    def feed():
        for batch in _batches(path, limit, batch_size):
            raw_chunks.append(pa.array(batch, pa.string()))
            yield batch

    for f, s, c, n in _map(_process, feed(), workers):
        fam.append(f)
        stat.append(s)
        canon.append(c)
        fails.update(n)
    table = pa.table(
        {
            "family": pa.chunked_array(fam, pa.string()),
            "status": pa.chunked_array(stat, pa.string()),
            "canonical": pa.chunked_array(canon, pa.string()),
        }
    )
    return table, pa.chunked_array(raw_chunks, pa.string()), {s: fails[s] for s in _STAGES}


def _value_counts(arr) -> dict:
    return {d["values"]: d["counts"] for d in pc.value_counts(arr).to_pylist()}


def distinct_forms(table) -> int:
    mask = pc.and_(pc.equal(table["status"], STATUS_TIER1), pc.not_equal(table["canonical"], ""))
    return pc.count_distinct(pc.filter(table["canonical"], mask)).as_py()


def summarize(table, fails) -> dict:
    status = table["status"]
    templates = pc.filter(table["family"], pc.equal(status, STATUS_TEMPLATE))
    tier1_fam = pc.filter(table["family"], pc.equal(status, STATUS_TIER1))
    counts = _value_counts(tier1_fam)
    return {
        "records": len(table),
        "status_counts": {s: _value_counts(status).get(s, 0) for s in STATUSES},
        "templates_by_family": dict(
            sorted(_value_counts(templates).items(), key=lambda kv: -kv[1])
        ),
        "vehicles_to_tier1": counts.get("vehiculo_referencia", 0),
        "distinct_canonical_forms": distinct_forms(table),
        "idempotence_failures": fails,
    }


def _changed(old, new):
    neq = pc.not_equal(old, new)
    null_mismatch = pc.not_equal(pc.is_null(old), pc.is_null(new))
    return pc.or_(pc.fill_null(neq, False), null_mismatch)


def compare(old, new, raw, *, n_examples=30, n_transitions=20, seed=0) -> dict:
    if len(old) != len(new):
        raise SystemExit(f"--compare file has {len(old):,} rows, this run has {len(new):,}")
    old = old.combine_chunks()
    new = new.combine_chunks()
    raw = raw.combine_chunks() if isinstance(raw, pa.ChunkedArray) else raw
    fam = _changed(old["family"], new["family"])
    stat = _changed(old["status"], new["status"])
    canon = _changed(old["canonical"], new["canonical"])
    both_tier1 = pc.and_(
        pc.equal(old["status"], STATUS_TIER1), pc.equal(new["status"], STATUS_TIER1)
    )
    canon_t1 = pc.and_(canon, both_tier1)
    any_change = pc.or_(pc.or_(fam, stat), canon)

    idx = pc.indices_nonzero(any_change).to_pylist()
    rows = [
        {
            "raw": raw[i].as_py(),
            "old": (
                old["family"][i].as_py(),
                old["status"][i].as_py(),
                old["canonical"][i].as_py(),
            ),
            "new": (
                new["family"][i].as_py(),
                new["status"][i].as_py(),
                new["canonical"][i].as_py(),
            ),
        }
        for i in random.Random(seed).sample(idx, min(n_examples, len(idx)))
    ]
    t_idx = pc.indices_nonzero(canon_t1)
    pairs = pa.table(
        {"old": pc.take(old["canonical"], t_idx), "new": pc.take(new["canonical"], t_idx)}
    )
    top = (
        pairs.group_by(["old", "new"])
        .aggregate([("old", "count")])
        .sort_by([("old_count", "descending")])
        .slice(0, n_transitions)
        .to_pylist()
    )
    d_old, d_new = distinct_forms(old), distinct_forms(new)
    return {
        "records_changed": pc.sum(any_change).as_py() or 0,
        "family_changed": pc.sum(fam).as_py() or 0,
        "status_changed": pc.sum(stat).as_py() or 0,
        "canonical_changed_tier1": pc.sum(canon_t1).as_py() or 0,
        "distinct_forms_before": d_old,
        "distinct_forms_after": d_new,
        "distinct_forms_delta": d_new - d_old,
        "top_transitions": [(r["old"], r["new"], r["old_count"]) for r in top],
        "examples": rows,
    }


def _vocabulary_counts(batch: list[str]):
    words, mojibake = Counter(), set()
    for raw in batch:
        if "¿" in raw:
            mojibake.update(canonical._RE_MOJIBAKE_WORD.findall(raw))
        else:
            words.update(clean_text(raw).split())
    return words, mojibake


def build_mojibake_vocabulary(path, min_count=100, workers=None, limit=None) -> dict[str, int]:
    words, mojibake = Counter(), set()
    for w, m in _map(_vocabulary_counts, _batches(path, limit, 200_000), workers):
        words.update(w)
        mojibake.update(m)
    vocab = {}
    for word in mojibake:
        spellings = [clean_text(s) for s in canonical.mojibake_candidates(word)]
        best = max(spellings, key=lambda s: words.get(s, 0), default=None)
        if best is not None and words.get(best, 0) >= min_count:
            vocab[best] = words[best]
    return vocab


def write_vocabulary(vocab: dict[str, int], out, corpus_name: str, min_count: int) -> None:
    lines = [
        f"# Mojibake vocabulary: L1 word, tab, count in records holding no '¿' of {corpus_name}.",
        f"# Spellings of the corpus's '¿' words occurring at least {min_count} times.",
        "# Built by: python -m preprocessor.canonical_measure --build-mojibake-vocabulary",
    ]
    lines += [f"{w}\t{n}" for w, n in sorted(vocab.items())]
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m preprocessor.canonical_measure",
        description="Full-corpus measurement of the canonical preprocessing.",
    )
    parser.add_argument("--corpus", required=True, help="ITEMS corpus file (CRLF records)")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N records")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--save", help="write per-record family, status, canonical to this parquet")
    parser.add_argument("--compare", help="parquet from --save to compare this run against")
    parser.add_argument("--examples", type=int, default=30, help="changed records to print")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write the summary (and comparison) to this file")
    parser.add_argument(
        "--build-mojibake-vocabulary",
        metavar="PATH",
        help="write the mojibake vocabulary to PATH instead of measuring",
    )
    parser.add_argument("--vocabulary-min-count", type=int, default=100)
    args = parser.parse_args(argv)

    if args.build_mojibake_vocabulary:
        vocab = build_mojibake_vocabulary(
            args.corpus, args.vocabulary_min_count, args.workers, args.limit
        )
        write_vocabulary(
            vocab,
            args.build_mojibake_vocabulary,
            os.path.basename(args.corpus),
            args.vocabulary_min_count,
        )
        print(f"{len(vocab)} words written to {args.build_mojibake_vocabulary}")
        return 0

    start = time.time()
    table, raw, fails = measure(args.corpus, args.limit, args.workers)
    report = {
        "preprocessing_version": canonical.CANONICAL_PREPROCESSING_VERSION,
        "summary": summarize(table, fails),
    }
    if args.save:
        pq.write_table(table, args.save)
    if args.compare:
        report["comparison"] = compare(
            pq.read_table(args.compare), table, raw, n_examples=args.examples, seed=args.seed
        )
    report["seconds"] = round(time.time() - start, 1)
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
