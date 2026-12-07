from __future__ import annotations

import argparse
import random
from pathlib import Path

from einvoice.intake import pack_intake_rules
from labeling.cli.common import _write_groups
from labeling.cluster import group as group_vectors
from labeling.encode import encode, read_vectors, write_vectors
from labeling.io import _write_jsonl, read_keyed, read_routed, write_keyed, write_routed
from labeling.keys import KeyedItem, key_corpus
from labeling.routing import Outcome, route
from labeling.sample import coverage, partition
from preprocessor.canonical import iter_items


def _read_pass_through(path: Path | str) -> list[KeyedItem]:
    return [item for item, routed in read_routed(path) if routed.outcome == Outcome.PASS_THROUGH]


def _refuse_unavailable_torch_device(device: str) -> None:
    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if device not in available or available[device]:
        return
    raise SystemExit(
        f"--device {device} is not available here (torch reports "
        f"cuda={available['cuda']}, mps={available['mps']}). Run on a machine "
        f"where it is, or omit --device to use the CPU."
    )


def _cmd_key(args: argparse.Namespace) -> int:
    items = key_corpus(iter_items(args.input, limit=args.limit))
    count = write_keyed(args.output, items)
    print(count)
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    from einvoice.intake import IntakeRulesError, load_intake_rules
    from taxonomy.schema import load_taxonomy

    try:
        path = args.intake_rules or pack_intake_rules()
        intake = load_intake_rules(path, taxonomy=load_taxonomy(args.taxonomy))
    except (IntakeRulesError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    items = read_keyed(args.input)
    rows = [(item, route(item, intake)) for item in items]
    count = write_routed(args.output, rows)
    print(count)
    return 0


def _cmd_subsample(args: argparse.Namespace) -> int:
    pool = _read_pass_through(args.input)
    if args.size is not None and args.size < len(pool):
        pool = random.Random(args.seed).sample(pool, args.size)
    pool = sorted(pool, key=lambda item: item.key)
    count = write_keyed(args.output, pool)
    print(count)
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    items = read_keyed(args.input)
    texts = [item.representative for item in items]
    vectors = encode(texts, args.embedding_model, device=args.device)
    count = write_vectors(args.output, [item.key for item in items], vectors, args.device)
    print(count)
    return 0


def _cmd_group(args: argparse.Namespace) -> int:
    keys, vectors, _source_device = read_vectors(args.input)
    if args.device == "cpu" and len(vectors) > args.max_rows:
        raise SystemExit(
            f"group was given {len(vectors):,} rows on CPU; the full key set is "
            f"about 13.3 PFLOP of matrix products, which is roughly 11 hours here "
            f"and 11 to 28 minutes on a CUDA device. Run it with --device cuda, "
            f"reduce it with the subsample stage, or pass --max-rows deliberately."
        )
    if args.device != "cpu":
        _refuse_unavailable_torch_device(args.device)
    device = None if args.device == "cpu" else args.device
    ids = group_vectors(vectors, args.threshold, device=device)
    count = _write_groups(args.output, keys, ids)
    print(count)
    return 0


def _cmd_partition(args: argparse.Namespace) -> int:
    items = read_keyed(args.input)
    head, tail = partition(items, args.head_size)
    write_keyed(args.head_output, head)
    write_keyed(args.tail_output, tail)
    share = coverage(head, items)
    print(f"{len(head)} {share:.4f}")
    return 0


def _cmd_screen(args: argparse.Namespace) -> int:
    from collections import Counter

    from labeling.screen import screen

    kept, screened = [], []
    for item in read_keyed(args.input):
        pattern: object = screen(item.representative)
        if pattern is None:
            kept.append(item)
        else:
            screened.append(
                {
                    "key": item.key,
                    "representative": item.representative,
                    "raw_count": item.raw_count,
                    "pattern": pattern,
                }
            )
    write_keyed(args.kept, kept)
    _write_jsonl(args.screened, screened)
    print(f"kept {len(kept)} screened {len(screened)}")
    for pattern, count in sorted(Counter(row["pattern"] for row in screened).items()):
        print(f"{count:>7} {pattern}")
    return 0


def _cmd_corpus_dir(args: argparse.Namespace) -> int:
    from labeling.corpus_dir import CorpusDirError, existing_corpus_dir

    try:
        print(existing_corpus_dir())
    except CorpusDirError as error:
        raise SystemExit(str(error)) from None
    return 0
