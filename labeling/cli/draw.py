from __future__ import annotations

import argparse
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from labeling.cli.common import DEFAULT_FLOOR, _read_groups
from labeling.encode import read_vectors
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem
from labeling.sample import stratified


def _cmd_slices(args: argparse.Namespace) -> int:
    from labeling.slices import check_group_disjoint, nested_slices, withhold

    if args.human_size and args.human_output is None:
        raise SystemExit(f"--human-size {args.human_size} needs --human-output")
    groups = _read_groups(args.groups)
    candidates = []
    for path in args.input:
        candidates.extend(read_keyed(path))
    withheld_keys = {item.key for path in args.withhold for item in read_keyed(path)}
    sizes = [int(s) for s in args.sizes.split(",")]
    if any(later <= earlier for earlier, later in itertools.pairwise(sizes)):
        raise SystemExit(f"--sizes must be strictly ascending, got {args.sizes!r}")
    try:
        kept = withhold(candidates, groups, withheld_keys)
        machine = nested_slices(kept, groups, sizes, args.seed)
        by_size = dict(zip(sizes, machine))
        for size, rows in zip(sizes, machine):
            check_group_disjoint({i.key for i in rows}, withheld_keys, groups)
            write_keyed(f"{args.output_prefix}-{size}.jsonl", rows)
            print(f"{size} {len(rows)}")
        if args.human_size:
            largest = {i.key for i in by_size[max(sizes)]}
            human_pool = withhold(kept, groups, largest)
            (human,) = nested_slices(human_pool, groups, [args.human_size], args.seed + 1)
            check_group_disjoint({i.key for i in human}, withheld_keys | largest, groups)
            write_keyed(args.human_output, human)
            print(f"human {len(human)}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


def _cmd_composition(args: argparse.Namespace) -> int:
    import joblib
    import pandas

    from labeling.composition import composition_from_codes, write_composition
    from taxonomy.schema import load_taxonomy

    frame = pandas.read_parquet(args.parquet, columns=["label"])
    encoder = joblib.load(args.label_encoder)
    codes = [int(code) for code in encoder.inverse_transform(frame["label"].to_numpy())]
    composition = composition_from_codes(codes, load_taxonomy(args.taxonomy), source=args.parquet)
    write_composition(args.output, composition)
    nonzero = sum(1 for count in composition.counts.values() if count)
    print(
        f"{composition.rows} rows, {nonzero} categories with rows, {len(composition.counts) - nonzero} without"
    )
    return 0


def _cmd_lines(args: argparse.Namespace) -> int:
    from labeling.strata import write_lines

    print(write_lines(args.output, read_keyed(args.input)))
    return 0


def _cmd_stratify(args: argparse.Namespace) -> int:
    from collections import Counter

    from labeling.strata import strata_from_scores, write_strata

    items = read_keyed(args.pool)
    try:
        strata = strata_from_scores(args.scores, items)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    write_strata(args.output, strata)
    counts = Counter(strata.values())
    print(f"{len(strata)} keys, {counts.pop(None, 0)} with no stratum, {len(counts)} strata")
    for stratum, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{count:>9} {stratum}")
    return 0


def _withhold_similar(
    kept: Sequence[KeyedItem], withheld: set[str], vectors_path: Path | str, threshold: float
) -> tuple[list[KeyedItem], int]:
    from labeling.slices import nearest

    keys, vectors, _device = read_vectors(vectors_path)
    row_of = {key: row for row, key in enumerate(keys)}
    withheld_keys = sorted(withheld)
    missing = [key for key in [item.key for item in kept] + withheld_keys if key not in row_of]
    if missing:
        raise ValueError(f"{len(missing)} keys have no vector in --vectors, first {missing[0]!r}")
    _index, similarity = nearest(
        vectors[[row_of[item.key] for item in kept]],
        vectors[[row_of[key] for key in withheld_keys]],
    )
    close = similarity >= threshold
    return [item for item, near in zip(kept, close) if not near], int(close.sum())


def _draw_uniform(
    pool: Sequence[KeyedItem],
    groups: dict[str, int],
    withheld: set[str],
    sizes: Sequence[int],
    seed: int,
    *,
    similar: float | None = None,
    vectors_path: Path | str | None = None,
) -> tuple[list[tuple[int, list[KeyedItem]]], dict[str, Any]]:
    from labeling.slices import _group_of, check_group_disjoint, withhold

    kept = withhold(pool, groups, withheld)
    excluded = 0
    if similar is not None:
        kept, excluded = _withhold_similar(kept, withheld, vectors_path, similar)  # type: ignore[arg-type]
    ids = _group_of(kept, groups)
    order = stratified(kept, ids, sizes[-1], seed)
    if len(order) < sizes[-1]:
        raise ValueError(
            f"size {sizes[-1]} exceeds the {len(kept)} keys available after withholding"
        )
    report: dict[str, Any] = {
        "mode": "uniform",
        "unit": "near-duplicate group",
        "seed": seed,
        "pool_keys": len(pool),
        "withheld_keys": len(withheld),
        "available_keys": len(kept),
        "available_groups": len(set(ids.tolist())),
        "similar_threshold": similar,
        "similar_excluded_keys": excluded,
        "sizes": {},
    }
    draws = []
    for size in sizes:
        drawn = order[:size]
        keys = {item.key for item in drawn}
        if withheld:
            check_group_disjoint(keys, withheld, groups)
        draws.append((size, drawn))
        report["sizes"][str(size)] = {
            "keys": len(drawn),
            "groups": len({groups[key] for key in keys}),
        }
    return draws, report


def _draw_stratified(
    pool: Sequence[KeyedItem],
    groups: dict[str, int],
    withheld: set[str],
    sizes: Sequence[int],
    args: argparse.Namespace,
) -> tuple[list[tuple[int, list[KeyedItem]]], dict[str, Any]]:
    from labeling.allocation import allocate
    from labeling.composition import read_composition
    from labeling.slices import check_group_disjoint, withhold
    from labeling.strata import read_strata, stratum_orders, take

    floor = DEFAULT_FLOOR if args.floor is None else args.floor
    kept = withhold(pool, groups, withheld)
    orders = stratum_orders(kept, groups, read_strata(args.strata), args.seed)
    available = {stratum: len(order) for stratum, order in orders.items()}
    if args.proportional:
        counts, mix = dict(available), "proportional"
    else:
        composition = read_composition(args.composition)
        counts, mix = composition.counts, composition.source
        for stratum in counts:
            available.setdefault(stratum, 0)
    report: dict[str, Any] = {"floor": floor, "seed": args.seed, "composition": mix, "sizes": {}}
    previous: set[str] = set()
    draws = []
    for size in sizes:
        allocation = allocate(counts, available, size, floor)
        drawn = take(orders, allocation)
        keys = {item.key for item in drawn}
        if not previous <= keys:
            raise ValueError(f"draw of {size} is not a superset of the draw before it")
        if withheld:
            check_group_disjoint(keys, withheld, groups)
        draws.append((size, drawn))
        report["sizes"][str(size)] = allocation.to_json()
        previous = keys
    return draws, report


def _check_withhold_similar(args: argparse.Namespace) -> None:
    if args.withhold_similar is None:
        if args.vectors is not None:
            raise SystemExit("--vectors is read only with --withhold-similar")
        return
    if not args.uniform:
        raise SystemExit("--withhold-similar applies only to --uniform")
    if args.vectors is None:
        raise SystemExit("--withhold-similar needs --vectors")
    if not args.withhold:
        raise SystemExit("--withhold-similar needs --withhold")
    if not 0 < args.withhold_similar <= 1:
        raise SystemExit(
            f"--withhold-similar must be a cosine similarity in (0, 1], got {args.withhold_similar}"
        )


def _check_strata_flags(args: argparse.Namespace) -> None:
    if args.uniform:
        stray = [
            flag
            for flag, given in (
                ("--strata", args.strata is not None),
                ("--composition", args.composition is not None),
                ("--proportional", args.proportional),
                ("--floor", args.floor is not None),
            )
            if given
        ]
        if stray:
            raise SystemExit(f"--uniform draws without strata; drop {', '.join(stray)}")
        return
    if args.strata is None:
        raise SystemExit("a stratified draw needs --strata; pass --uniform to draw without strata")
    if (args.composition is None) == (not args.proportional):
        raise SystemExit("give exactly one of --composition or --proportional")


def _draw_sizes(raw: str) -> list[int]:
    sizes = [int(s) for s in raw.split(",")]
    if any(size <= 0 for size in sizes):
        raise SystemExit(f"every size must be positive, got {raw!r}")
    if any(later <= earlier for earlier, later in itertools.pairwise(sizes)):
        raise SystemExit(f"--sizes must be strictly ascending, got {raw!r}")
    return sizes


def _cmd_draw(args: argparse.Namespace) -> int:
    import json

    from labeling.io import _atomic_write

    _check_withhold_similar(args)
    _check_strata_flags(args)
    sizes = _draw_sizes(args.sizes)
    groups = _read_groups(args.groups)
    withheld = {item.key for path in args.withhold for item in read_keyed(path)}
    try:
        pool = read_keyed(args.pool)
        if args.uniform:
            draws, report = _draw_uniform(
                pool,
                groups,
                withheld,
                sizes,
                args.seed,
                similar=args.withhold_similar,
                vectors_path=args.vectors,
            )
        else:
            draws, report = _draw_stratified(pool, groups, withheld, sizes, args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for size, drawn in draws:
        write_keyed(f"{args.output_prefix}-{size}.jsonl", drawn)
        print(f"{size} {len(drawn)}")
    report_name = "draw" if args.uniform else "allocation"
    with _atomic_write(f"{args.output_prefix}-{report_name}.json", "w", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0
