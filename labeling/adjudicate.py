from __future__ import annotations

import csv
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from einvoice.intake import INSUFFICIENT_INFORMATION, NOT_GOODS_OR_SERVICES
from labeling.io import _atomic_write, _rows, _write_jsonl
from labeling.review_xlsx import NOTE_COLUMNS, fill_xlsx, read_xlsx, write_xlsx
from taxonomy.schema import Taxonomy

if TYPE_CHECKING:
    from labeling.agreement import AgreementReport

ABSTAIN = "ABSTAIN"
OUT_OF_SCOPE_LABELS: dict[str, str] = {
    "No clasificado": NOT_GOODS_OR_SERVICES,
    "Sin información suficiente": INSUFFICIENT_INFORMATION,
}


def _fold(text: str) -> str:
    stripped = "".join(
        c for c in unicodedata.normalize("NFKD", text.strip()) if not unicodedata.combining(c)
    )
    return stripped.casefold()


@dataclass(frozen=True)
class GoldRow:
    key: str
    description: str
    category: str | None
    source: str = "hitl_review"
    guidelines: str | None = None
    reason: str | None = None


def write_gold(path: Path | str, rows: Iterable[GoldRow]) -> int:
    return _write_jsonl(
        path,
        (
            {
                "key": row.key,
                "description": row.description,
                "category": row.category,
                "source": row.source,
                **({"guidelines": row.guidelines} if row.guidelines is not None else {}),
                **({"reason": row.reason} if row.reason is not None else {}),
            }
            for row in rows
        ),
    )


def _format(path: Path | str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise ValueError(
            f"{path}: a review sheet is .csv or .xlsx, not {suffix or 'no extension'!r}"
        )
    return suffix


def choices(taxonomy: Taxonomy) -> list[str]:
    return [*sorted((c.name for c in taxonomy.categories), key=_fold), *OUT_OF_SCOPE_LABELS]


def _named(rows: list[dict], taxonomy: Taxonomy) -> list[dict]:
    names = {c.id: c.name for c in taxonomy.categories}
    return [
        {
            column: value if column in ("key", "description") else names.get(value, value)
            for column, value in row.items()
        }
        for row in rows
    ]


def _write_sheet(
    path: Path, columns: list[str], rows: list[dict], taxonomy: Taxonomy | None
) -> int:
    if _format(path) == ".xlsx":
        if taxonomy is None:
            raise ValueError(f"{path}: an xlsx review sheet needs the taxonomy for its pick list")
        return write_xlsx(path, columns, _named(rows, taxonomy), choices(taxonomy))
    with _atomic_write(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _read_sheet(path: Path) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    if _format(path) == ".xlsx":
        return read_xlsx(path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [(reader.line_num, row) for row in reader]
        return list(reader.fieldnames or []), rows


def _bucket(row: dict) -> int:
    if row["agree"] is False:
        return 0
    if row["agree"] is None:
        return 1
    return 2


def _proposal_cell(proposal: dict | None) -> str:
    if proposal is None:
        return ""
    return proposal["category"] or ABSTAIN


def _agree_cell(agree: bool | None) -> str:
    return "" if agree is None else ("TRUE" if agree else "FALSE")


def export_sheet(proposals_path: Path, sheet_path: Path, taxonomy: Taxonomy | None = None) -> int:
    _format(sheet_path)
    rows = [row for _number, row in _rows(proposals_path)]
    for row in rows:
        if "proposals" not in row:
            raise ValueError(
                f"row {row.get('key')!r} in {proposals_path} has no 'proposals' map; "
                f"the file predates the proposals format the sheet is built from"
            )
    proposers = list(rows[0]["proposals"]) if rows else []
    for row in rows:
        if list(row["proposals"]) != proposers:
            raise ValueError(
                f"row {row['key']!r} lists proposers {list(row['proposals'])}, expected {proposers}"
            )
    columns = ["key", "description", *proposers, "agree", "decision"]
    if len(set(columns)) != len(columns) or set(NOTE_COLUMNS) & set(proposers):
        raise ValueError(f"a proposer name collides with a fixed column: {proposers}")
    rows = sorted(rows, key=_bucket)
    return _write_sheet(
        sheet_path,
        columns,
        [
            {
                "key": row["key"],
                "description": row["description"],
                **{name: _proposal_cell(row["proposals"].get(name)) for name in proposers},
                "agree": _agree_cell(row["agree"]),
                "decision": "",
            }
            for row in rows
        ],
        taxonomy,
    )


def import_sheet(
    sheet_path: Path, taxonomy: Taxonomy, *, guidelines: str | None = None
) -> list[GoldRow]:
    known_ids = {c.id for c in taxonomy.categories}
    known_names = {c.name.casefold(): c.id for c in taxonomy.categories}
    out_of_scope = {_fold(label): reason for label, reason in OUT_OF_SCOPE_LABELS.items()}
    header, rows = _read_sheet(sheet_path)
    for column in ("key", "description", "decision"):
        if column not in header:
            raise ValueError(f"{sheet_path} has no {column!r} column")
    results: list[GoldRow] = []
    seen: dict[str, int] = {}
    for line, row in rows:
        key = row["key"]
        if key in seen:
            raise ValueError(
                f"{sheet_path} line {line}: duplicate key {key!r}, first on line {seen[key]}"
            )
        seen[key] = line
        decision = (row.get("decision") or "").strip()
        if not decision:
            raise ValueError(f"{sheet_path} line {line}: blank decision for key {key!r}")
        reason = None
        if decision.upper() == ABSTAIN:
            category = None
        elif _fold(decision) in out_of_scope:
            category, reason = None, out_of_scope[_fold(decision)]
        elif decision in known_ids:
            category = decision
        elif decision.casefold() in known_names:
            category = known_names[decision.casefold()]
        else:
            raise ValueError(
                f"{sheet_path} line {line}: unknown decision {decision!r} for key "
                f"{key!r}, not a taxonomy id, name, "
                f"{', '.join(OUT_OF_SCOPE_LABELS)} or ABSTAIN"
            )
        results.append(
            GoldRow(key, row["description"], category, guidelines=guidelines, reason=reason)
        )
    return results


def export_blank(keyed_path: Path, sheet_path: Path, taxonomy: Taxonomy | None = None) -> int:
    from labeling.io import read_keyed

    _format(sheet_path)
    items = read_keyed(keyed_path)
    return _write_sheet(
        sheet_path,
        ["key", "description", "decision"],
        [{"key": item.key, "description": item.representative, "decision": ""} for item in items],
        taxonomy,
    )


def convert_sheet(csv_path: Path, xlsx_path: Path, taxonomy: Taxonomy) -> int:
    if _format(xlsx_path) != ".xlsx":
        raise ValueError(f"{xlsx_path}: convert writes an .xlsx")
    columns, rows = _read_sheet(csv_path)
    for column in ("key", "description", "decision"):
        if column not in columns:
            raise ValueError(f"{csv_path} has no {column!r} column")
    return _write_sheet(xlsx_path, columns, [row for _line, row in rows], taxonomy)


def compare_sheets(a_sheet: Path, b_sheet: Path, taxonomy: Taxonomy) -> AgreementReport:
    from labeling.agreement import compare

    a = {row.key: row.category for row in import_sheet(a_sheet, taxonomy)}
    b = {row.key: row.category for row in import_sheet(b_sheet, taxonomy)}
    if set(a) != set(b):
        odd = sorted(set(a) ^ set(b))
        raise ValueError(
            f"the two sheets cover different keys ({len(odd)} differ, first {odd[:3]!r}); "
            f"an agreement figure needs identical keys"
        )
    return compare(a, b)


def _with_descriptions(rows: Iterable[GoldRow], descriptions: dict[str, str]) -> list[GoldRow]:
    return [replace(row, description=descriptions[row.key]) for row in rows]


def check_keys_against_keyed(keyed_path: Path, rows: Iterable[GoldRow]) -> list[GoldRow]:
    from labeling.io import read_keyed

    rows = list(rows)
    descriptions = {item.key: item.representative for item in read_keyed(keyed_path)}
    reviewed = {row.key for row in rows}
    expected = set(descriptions)
    missing, unknown = sorted(expected - reviewed), sorted(reviewed - expected)
    if missing or unknown:
        raise ValueError(
            f"{len(missing)} keys missing from the sheet, first {missing[:3]}; "
            f"{len(unknown)} sheet keys not in {keyed_path}, first {unknown[:3]}"
        )
    return _with_descriptions(rows, descriptions)


def merge_decisions(into_sheet: Path, from_sheet: Path, output_sheet: Path) -> int:
    if _format(into_sheet) != _format(output_sheet):
        raise ValueError(f"merge writes the same format it fills: {into_sheet} into {output_sheet}")
    decisions = {
        row["key"]: (row.get("decision") or "").strip() for _line, row in _read_sheet(from_sheet)[1]
    }
    columns, numbered = _read_sheet(into_sheet)
    for column in ("key", "decision"):
        if column not in columns:
            raise ValueError(f"{into_sheet} has no {column!r} column")
    rows = [row for _line, row in numbered]
    known = {row["key"] for row in rows}
    unknown = sorted(set(decisions) - known)
    if unknown:
        raise ValueError(f"{len(unknown)} source keys are not in the sheet, first {unknown[:3]!r}")
    if _format(into_sheet) == ".xlsx":
        return fill_xlsx(into_sheet, decisions, output_sheet)
    filled = 0
    for row in rows:
        decision = decisions.get(row["key"])
        if decision and not (row.get("decision") or "").strip():
            row["decision"] = decision
            filled += 1
    _write_sheet(output_sheet, columns, rows, None)
    return filled


def check_keys(proposals_path: Path, rows: Iterable[GoldRow]) -> list[GoldRow]:
    rows = list(rows)
    descriptions = {row["key"]: row["description"] for _n, row in _rows(proposals_path)}
    reviewed = [row.key for row in rows]
    proposed = list(descriptions)
    missing = [key for key in proposed if key not in set(reviewed)]
    unknown = [key for key in reviewed if key not in set(proposed)]
    if missing or unknown:
        raise ValueError(
            f"{len(missing)} proposal keys missing from the sheet, first {missing[:3]}; "
            f"{len(unknown)} sheet keys not in the proposals, first {unknown[:3]}; "
            f"a spreadsheet may have rewritten a key that looks like a number or date"
        )
    return _with_descriptions(rows, descriptions)
