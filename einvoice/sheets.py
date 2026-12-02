from __future__ import annotations

import contextlib
import datetime
import os
import re
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation


@contextlib.contextmanager
def _atomic_write(path: Path | str, mode: str = "w", **kwargs) -> IO:
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    try:
        with open(tmp, mode, **kwargs) as handle:
            yield handle
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


SHEET = "revision"
CHOICES_SHEET = "categorias"
CHOICES_NAME = "categorias_validas"
NOTES = "notes"
NOTE_COLUMNS = (NOTES, "nota")
_TEXT = ("key", "invoice_id", "description", "decision", *NOTE_COLUMNS)

_WIDTHS = {
    "key": 32,
    "description": 60,
    "agree": 9,
    "decision": 42,
    NOTES: 40,
    "nota": 40,
    "invoice_id": 20,
    "line_no": 8,
    "line_value": 12,
    "currency": 9,
    "band": 12,
    "tier1": 32,
    "tier1_confidence": 10,
    "suggestion": 42,
}
_OFF_LIST = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
_COUNT = re.compile(r"0|[1-9][0-9]{0,14}")


def _put(ws, row: int, column: int, value: str):
    cell = ws.cell(row=row, column=column)
    if value:
        cell.value = ILLEGAL_CHARACTERS_RE.sub("�", value)
        cell.data_type = "s"
    cell.number_format = "@"
    return cell


_OFF_LIST_ERROR = "Elija una categoria de la lista, No clasificado o Sin información suficiente."


def write_xlsx(
    path: Path | str,
    columns: list[str],
    rows: Iterable[Mapping[str, str]],
    choices: list[str],
    *,
    off_list_error: str = _OFF_LIST_ERROR,
) -> int:
    if not any(name in columns for name in NOTE_COLUMNS):
        columns = [*columns, NOTES]
    wb = Workbook()
    ws = wb.active
    ws.title = SHEET
    for index, name in enumerate(columns, start=1):
        _put(ws, 1, index, name).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(index)].width = _WIDTHS.get(name, 24)
    count = 0
    for count, row in enumerate(rows, start=1):
        for index, name in enumerate(columns, start=1):
            value = row.get(name) or ""
            if name not in _TEXT and _COUNT.fullmatch(value):
                ws.cell(row=count + 1, column=index, value=int(value))
            else:
                _put(ws, count + 1, index, value)

    listed = wb.create_sheet(CHOICES_SHEET)
    for index, choice in enumerate(["categoria", *choices], start=1):
        _put(listed, index, 1, choice)
    listed.column_dimensions["A"].width = 60
    listed.sheet_state = "hidden"
    listed.protection.sheet = True
    wb.defined_names[CHOICES_NAME] = DefinedName(
        CHOICES_NAME, attr_text=f"{CHOICES_SHEET}!$A$2:$A${len(choices) + 1}"
    )

    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{count + 1}"
    if count:
        letter = get_column_letter(columns.index("decision") + 1)
        decisions = f"{letter}2" if count == 1 else f"{letter}2:{letter}{count + 1}"
        validation = DataValidation(
            type="list",
            formula1=CHOICES_NAME,
            allow_blank=True,
            showErrorMessage=True,
            errorStyle="stop",
            errorTitle="Categoria no valida",
            error=off_list_error,
        )
        validation.add(decisions)
        ws.add_data_validation(validation)
        ws.conditional_formatting.add(
            decisions,
            FormulaRule(
                formula=[f'AND({letter}2<>"",COUNTIF({CHOICES_NAME},{letter}2)=0)'], fill=_OFF_LIST
            ),
        )
    with _atomic_write(path, "wb") as handle:
        wb.save(handle)
    return count


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return str(value)


def _open(path: Path | str, **kwargs):
    try:
        return load_workbook(path, **kwargs)
    except (zipfile.BadZipFile, InvalidFileException) as exc:
        raise ValueError(f"{path} is not an xlsx workbook: {exc}") from exc


def _whole(ws):
    if hasattr(ws, "reset_dimensions"):
        ws.reset_dimensions()
    return ws


def _header(values) -> list[str]:
    return [_text(v).strip() for v in values]


_ANSWER_COLUMNS = ("key", "description", "decision")


def _sheet(wb, path, required: tuple[str, ...] = _ANSWER_COLUMNS):
    if SHEET in wb.sheetnames:
        return _whole(wb[SHEET])
    answers = []
    for ws in map(_whole, wb.worksheets):
        header = set(_header(next(ws.iter_rows(max_row=1, values_only=True), ())))
        if all(column in header for column in required):
            answers.append(ws)
    columns = ", ".join(required[:-1]) + f" and {required[-1]}"
    if not answers:
        raise ValueError(f"{path} has no {SHEET!r} sheet and no sheet with {columns} columns")
    if len(answers) > 1:
        names = ", ".join(repr(ws.title) for ws in answers)
        raise ValueError(
            f"{path} has {len(answers)} sheets with {columns} columns ({names}); "
            f"name the answer sheet {SHEET!r}"
        )
    return answers[0]


def read_xlsx(
    path: Path | str, *, columns: tuple[str, ...] = _ANSWER_COLUMNS
) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    wb = _open(path, read_only=True, data_only=True)
    try:
        values = _sheet(wb, path, columns).iter_rows(values_only=True)
        header = _header(next(values, ()))
        rows = []
        for line, row in enumerate(values, start=2):
            cells = [_text(v) for v in row]
            if any(cell.strip() for cell in cells):
                rows.append((line, dict(zip(header, cells + [""] * (len(header) - len(cells))))))
        return header, rows
    finally:
        wb.close()


def fill_xlsx(into: Path | str, decisions: Mapping[str, str], output: Path | str) -> int:
    wb = _open(into)
    ws = _sheet(wb, into)
    header = _header(c.value for c in ws[1])
    for column in ("key", "decision"):
        if column not in header:
            raise ValueError(f"{into} has no {column!r} column")
    key_at, decision_at = header.index("key"), header.index("decision")
    filled = 0
    for row in ws.iter_rows(min_row=2):
        decision = decisions.get(_text(row[key_at].value))
        if decision and not _text(row[decision_at].value).strip():
            row[decision_at].value = decision
            row[decision_at].data_type = "s"
            filled += 1
    with _atomic_write(output, "wb") as handle:
        wb.save(handle)
    return filled
