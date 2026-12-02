from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter

import pandas as pd
import yaml

from profiles.pack import current_pack
from taxonomy.schema import Category, Taxonomy, validate_taxonomy

DEFAULT_SHEET = "PROPUESTA"
CODE_COLUMN = "COD_CATEGORIA_PROP"
NAME_COLUMN = "DESCRIPCION_CATEGORIA_PROP"
DEFAULT_VERSION = "v1"


def slugify(label: str) -> str:
    text = unicodedata.normalize("NFKD", str(label))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return text


def load_categories(xlsx_path: str, sheet: str = DEFAULT_SHEET) -> pd.DataFrame:
    excel = pd.ExcelFile(xlsx_path)
    matches = [s for s in excel.sheet_names if s.strip().lower() == sheet.strip().lower()]
    if not matches:
        raise ValueError(f"sheet '{sheet}' not found in {xlsx_path}; got {excel.sheet_names}")
    df = pd.read_excel(excel, sheet_name=matches[0])

    missing = {CODE_COLUMN, NAME_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"{xlsx_path} sheet {matches[0]} is missing columns: {sorted(missing)}")

    out = df[[CODE_COLUMN, NAME_COLUMN]].rename(
        columns={CODE_COLUMN: "source_code", NAME_COLUMN: "name"}
    )
    out["name"] = out["name"].astype(str).str.strip()
    return out.reset_index(drop=True)


def build_taxonomy(categories_df: pd.DataFrame, version: str = DEFAULT_VERSION) -> Taxonomy:
    categories = [
        Category(
            id=slugify(row["name"]),
            name=row["name"],
            description=row["name"],
            source_code=int(row["source_code"]),
        )
        for _, row in categories_df.iterrows()
    ]

    counts = Counter(c.id for c in categories)
    duplicates = sorted(cid for cid, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate category id after slugify: {duplicates}")

    return Taxonomy(version=version, categories=categories)


def write_taxonomy_yaml(taxonomy: Taxonomy, out_path: str) -> None:
    payload = {
        "version": taxonomy.version,
        "categories": [
            {
                "id": c.id,
                **({"source_code": c.source_code} if c.source_code is not None else {}),
                "name": c.name,
                "description": c.description,
                **({"parent_id": c.parent_id} if c.parent_id else {}),
            }
            for c in taxonomy.categories
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a versioned taxonomy YAML from a category spreadsheet."
    )
    parser.add_argument("source", help="path to the .xlsx holding the proposed categories")
    parser.add_argument("--sheet", default=DEFAULT_SHEET, help="sheet name (case-insensitive)")
    parser.add_argument("--output", default=str(current_pack().taxonomy), help="output YAML path")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="taxonomy version label")
    args = parser.parse_args(argv)

    taxonomy = build_taxonomy(load_categories(args.source, args.sheet), version=args.version)
    errors = validate_taxonomy(taxonomy)
    if errors:
        raise SystemExit("\n".join(errors))
    write_taxonomy_yaml(taxonomy, args.output)
    print(f"{len(taxonomy.categories)} categories written to {args.output}")


if __name__ == "__main__":
    main()
