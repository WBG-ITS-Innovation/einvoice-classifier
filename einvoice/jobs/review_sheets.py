from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from einvoice.sheets import NOTE_COLUMNS, read_xlsx, write_xlsx
from einvoice.types import ABSTAINED, REVIEWER_OUT_OF_SCOPE, ItemState

if TYPE_CHECKING:
    from einvoice.ports import ItemStore
    from einvoice.types import ClassificationResult, Prediction
    from taxonomy.schema import Taxonomy

REVIEW_OUT_OF_SCOPE_CHOICE = "fuera de alcance: no es un bien ni un servicio"
REVIEW_SHEET_COLUMNS = (
    "invoice_id",
    "line_no",
    "description",
    "line_value",
    "currency",
    "band",
    "tier1",
    "tier1_confidence",
    "suggestion",
    "decision",
)
_REVIEW_SHEET_KEYS = ("invoice_id", "line_no", "decision")
_WHOLE_NUMBER = re.compile(r"[0-9]+")
MAX_LINE_NO = 2**31 - 1


def _fold(text: str) -> str:
    stripped = "".join(
        c for c in unicodedata.normalize("NFKD", text.strip()) if not unicodedata.combining(c)
    )
    return " ".join(stripped.casefold().split())


def _category_names(taxonomy: Taxonomy) -> dict[str, str]:
    named: dict[str, str] = {}
    for category in taxonomy.categories:
        folded = _fold(category.name)
        if folded in named or folded == _fold(REVIEW_OUT_OF_SCOPE_CHOICE):
            raise ValueError(
                f"taxonomy {taxonomy.version} has two choices named {category.name!r}; "
                "a review sheet picks a category by name, so each name must be unique"
            )
        named[folded] = category.id
    return named


def review_choices(taxonomy: Taxonomy) -> list[str]:
    _category_names(taxonomy)
    return [*sorted((c.name for c in taxonomy.categories), key=_fold), REVIEW_OUT_OF_SCOPE_CHOICE]


def _suggestion(predictions: Sequence[Prediction] | None, names: dict[str, str]) -> str:
    if not predictions:
        return ""
    if predictions[0].category == ABSTAINED:
        return REVIEW_OUT_OF_SCOPE_CHOICE
    return names.get(predictions[0].category, predictions[0].category)


def _review_row(result: ClassificationResult, names: dict[str, str]) -> dict[str, str]:
    item = result.item
    tier1 = (result.tier_predictions.get("tier1") or [None])[0]  # type: ignore[list-item]
    suggestion = _suggestion(result.tier_predictions.get("tier3"), names)
    return {
        "invoice_id": item.invoice_id,
        "line_no": str(item.line_no),
        "description": item.description,
        "line_value": "" if item.line_value is None else str(item.line_value),
        "currency": item.currency or "",
        "band": result.thresholds.band_id if result.thresholds else "",
        "tier1": names.get(tier1.category, tier1.category) if tier1 else "",
        "tier1_confidence": f"{tier1.confidence:.2f}" if tier1 else "",
        "suggestion": suggestion,
        "decision": suggestion,
    }


def export_reviews(
    store: ItemStore,
    taxonomy: Taxonomy,
    path: Path | str,
    *,
    limit: int,
    bands: Sequence[str] | None = None,
) -> int:
    choices = review_choices(taxonomy)
    names = {c.id: c.name for c in taxonomy.categories}
    queued = store.review_queue(limit, bands=bands)
    return write_xlsx(
        path,
        list(REVIEW_SHEET_COLUMNS),
        [_review_row(r, names) for r in queued],
        choices,
        off_list_error=f"Elija una categoria de la lista o {REVIEW_OUT_OF_SCOPE_CHOICE}.",
    )


@dataclass(frozen=True)
class ReviewImportReport:
    recorded: int
    refused: tuple[tuple[str, str], ...]


def _refusal(store: ItemStore, invoice_id: str, line_no: int) -> str | None:
    current = store.get_result(invoice_id, line_no)
    if current is None:
        return "no such line"
    if current.review is not None:
        return "already decided"
    if current.state is not ItemState.LOW_CONFIDENCE:
        return f"not awaiting review; it is {current.state.value}"
    return None


def _note(row: dict[str, str]) -> str | None:
    return next((row[c].strip() for c in NOTE_COLUMNS if (row.get(c) or "").strip()), None)


def _line_no_refusal(raw_line_no: str) -> str | None:
    if not _WHOLE_NUMBER.fullmatch(raw_line_no):
        return f"line_no {raw_line_no!r} is not a whole number"
    if len(raw_line_no.lstrip("0")) > len(str(MAX_LINE_NO)) or int(raw_line_no) > MAX_LINE_NO:
        return f"line_no {raw_line_no!r} is out of range"
    return None


def _choice(
    decision: str, names: dict[str, str], taxonomy: Taxonomy
) -> tuple[dict[str, Any] | None, str | None]:
    if not decision:
        return None, "no decision"
    if _fold(decision) == _fold(REVIEW_OUT_OF_SCOPE_CHOICE):
        return {"out_of_scope_reason": REVIEWER_OUT_OF_SCOPE}, None
    if _fold(decision) in names:
        return {"category": names[_fold(decision)]}, None
    return None, f"{decision!r} is not a category in taxonomy {taxonomy.version}"


def _record(
    store: ItemStore,
    key: tuple[str, int],
    choice: dict[str, Any],
    row: dict[str, str],
    *,
    by: str,
    at: datetime,
) -> str | None:
    reason = _refusal(store, *key)
    if reason is None and not store.record_review(*key, **choice, by=by, at=at, note=_note(row)):
        reason = _refusal(store, *key) or "already decided"
    return reason


def _import_row(
    store: ItemStore,
    line: int,
    row: dict[str, str],
    *,
    taxonomy: Taxonomy,
    names: dict[str, str],
    seen: dict[tuple[str, int], int],
    by: str,
    at: datetime,
) -> str | None:
    raw_line_no = row["line_no"].strip()
    refusal = _line_no_refusal(raw_line_no)
    if refusal is not None:
        return refusal
    key = (row["invoice_id"].strip(), int(raw_line_no))
    if key in seen:
        return f"repeats sheet line {seen[key]}"
    seen[key] = line
    choice, refusal = _choice(row["decision"].strip(), names, taxonomy)
    if choice is None:
        return refusal
    return _record(store, key, choice, row, by=by, at=at)


def import_reviews(
    store: ItemStore, taxonomy: Taxonomy, path: Path | str, *, by: str, at: datetime
) -> ReviewImportReport:
    names = _category_names(taxonomy)
    header, rows = read_xlsx(path, columns=_REVIEW_SHEET_KEYS)
    for column in _REVIEW_SHEET_KEYS:
        if column not in header:
            raise ValueError(f"{path} has no {column!r} column")
    recorded = 0
    refused: list[tuple[str, str]] = []
    seen: dict[tuple[str, int], int] = {}
    for line, row in rows:
        reason = _import_row(
            store, line, row, taxonomy=taxonomy, names=names, seen=seen, by=by, at=at
        )
        if reason is None:
            recorded += 1
        else:
            refused.append((f"{row['invoice_id'].strip()}/{row['line_no'].strip()}", reason))
    return ReviewImportReport(recorded=recorded, refused=tuple(refused))
