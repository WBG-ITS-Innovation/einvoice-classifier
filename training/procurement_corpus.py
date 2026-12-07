from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from einvoice.corpus import LabeledExample, cap_per_category, prepare_examples
from profiles.pack import current_pack
from taxonomy.schema import load_taxonomy

DELIMITER = "\x01"

SHEET = "match-6-digitos"

CHUNK_ROWS = 500_000

_TEXT_COLUMN = "descripcion_usuario"
_FALLBACK_COLUMN = "descripcion_articulo"
_CLASS_COLUMN = "clase_unspsc"


class ExtractionError(Exception): ...


@dataclass(frozen=True)
class ExtractionCounts:
    read: int
    unmapped: int
    empty: int
    fell_back: int
    kept: int


def read_crosswalk(workbook: Path | str, *, sheet: str = SHEET) -> dict[int, str]:
    import pandas

    frame = pandas.read_excel(workbook, sheet_name=sheet)
    missing = [c for c in (_CLASS_COLUMN, "COD_CATEGORIA_PROP") if c not in frame.columns]
    if missing:
        raise ExtractionError(
            f"{workbook} sheet {sheet!r} has columns {sorted(frame.columns)}; "
            f"expected {missing[0]!r} among them"
        )
    pairs = frame[["COD_CATEGORIA_PROP", _CLASS_COLUMN]].dropna()
    return {int(unspsc): str(int(code)) for code, unspsc in pairs.itertuples(index=False)}


def extract(
    csv_path: Path | str,
    crosswalk: Mapping[int, str],
    taxonomy,
) -> tuple[list[LabeledExample], ExtractionCounts]:
    import pandas

    by_code = {
        str(category.source_code): category.id
        for category in taxonomy.categories
        if category.source_code is not None
    }

    examples: list[LabeledExample] = []
    read = unmapped = empty = fell_back = 0
    for chunk in pandas.read_csv(
        csv_path,
        sep=DELIMITER,
        quotechar='"',
        doublequote=True,
        usecols=[_TEXT_COLUMN, _FALLBACK_COLUMN, _CLASS_COLUMN],
        dtype={_TEXT_COLUMN: "string", _FALLBACK_COLUMN: "string", _CLASS_COLUMN: "Int64"},
        chunksize=CHUNK_ROWS,
    ):
        read += len(chunk)
        user = chunk[_TEXT_COLUMN].fillna("").str.strip()
        article = chunk[_FALLBACK_COLUMN].fillna("").str.strip()
        text = user.where(user != "", article)
        for description, unspsc, from_user in zip(text, chunk[_CLASS_COLUMN], user != ""):
            if not description:
                empty += 1
                continue
            code = None if pandas.isna(unspsc) else crosswalk.get(int(unspsc))
            if code is None:
                unmapped += 1
                continue
            category = by_code.get(code)
            if category is None:
                raise ExtractionError(
                    f"the crosswalk maps a class to source code {code!r}, which "
                    f"taxonomy {taxonomy.version} does not carry"
                )
            examples.append(LabeledExample(description=description, category=category))
            if not from_user:
                fell_back += 1

    return examples, ExtractionCounts(
        read=read, unmapped=unmapped, empty=empty, fell_back=fell_back, kept=len(examples)
    )


def write_jsonl(examples: Sequence[LabeledExample], out: Path | str) -> int:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(
            json.dumps({"description": e.description, "category": e.category}, ensure_ascii=False)
            + "\n"
            for e in examples
        ),
        encoding="utf-8",
    )
    return len(examples)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m training.procurement_corpus",
        description="extract, prepare and cap the procurement corpus into a portable JSONL",
    )
    parser.add_argument("--csv", default="data/procurement.csv")
    parser.add_argument("--workbook", default="data/procurement-categories.xlsx")
    parser.add_argument("--sheet", default=SHEET)
    parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--max-per-category",
        type=int,
        default=0,
        help="cap applied after preparation; 0 means no cap rather than a cap of zero",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    taxonomy = load_taxonomy(args.taxonomy)
    crosswalk = read_crosswalk(args.workbook, sheet=args.sheet)
    print(f"crosswalk: {len(crosswalk)} classes over {len(set(crosswalk.values()))} categories")

    examples, counts = extract(args.csv, crosswalk, taxonomy)
    print(
        f"export {counts.read} rows: dropped {counts.unmapped} whose class maps to no "
        f"category, {counts.empty} carrying no text; {counts.kept} remain, "
        f"{counts.fell_back} of them from {_FALLBACK_COLUMN}"
    )

    examples, prepared = prepare_examples(examples)
    print(
        f"prepared {prepared.read} rows: dropped {prepared.conflicting} under a text "
        f"carrying more than one category, {prepared.short} too short after cleaning, "
        f"{prepared.duplicate} repeating a text already kept; {prepared.kept} remain"
    )

    if args.max_per_category:
        examples = cap_per_category(examples, args.max_per_category, seed=args.seed)
        print(f"capped at {args.max_per_category} per category: {len(examples)} rows")

    written = write_jsonl(examples, args.out)
    print(
        f"wrote {written} rows over {len({e.category for e in examples})} categories to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
