from __future__ import annotations

import difflib
import os
from collections.abc import Mapping
from pathlib import Path

from einvoice import config
from einvoice.setup.common import (
    ASSIGNMENT,
    DOUBLE_QUOTED_ESCAPE,
    DSN_NAMES,
    ESCAPES,
    INLINE_COMMENT,
    NEEDS_QUOTES,
    SECRET_NAMES,
    SetupError,
)


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        return raw[1:-1]
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return DOUBLE_QUOTED_ESCAPE.sub(lambda m: ESCAPES.get(m.group(1), m.group(1)), raw[1:-1])
    return INLINE_COMMENT.sub("", raw)


def read_env(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = ASSIGNMENT.match(line)
        if match and match.group(1) is None:
            values[match.group(2)] = _unquote(match.group(3))
    return values


def render_value(name: str, value: str) -> str:
    if "\n" in value or "\r" in value:
        raise SetupError(f"{name} cannot hold a line break")
    if not NEEDS_QUOTES.search(value) and "'" not in value:
        return value
    if "'" not in value:
        return f"'{value}'"
    if "$" in value:
        raise SetupError(
            f"{name} cannot hold both a single quote and a $: compose would read it differently"
        )
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def apply_updates(text: str, updates: Mapping[str, str | None]) -> str:
    lines = text.splitlines()
    for name, value in updates.items():
        active = [i for i, line in enumerate(lines) if _is(line, name, commented=False)]
        commented = [i for i, line in enumerate(lines) if _is(line, name, commented=True)]
        unset = f"# {name}="
        if value is None:
            for i in sorted(active + commented):
                lines[i] = unset
            continue
        assignment = f"{name}={render_value(name, value)}"
        target = active[-1] if active else (commented[0] if commented else None)
        if target is None:
            lines.append(assignment)
        else:
            lines[target] = assignment
        for i in active:
            if i != target:
                lines[i] = unset
    return "\n".join(lines) + "\n"


def _is(line: str, name: str, *, commented: bool) -> bool:
    match = ASSIGNMENT.match(line)
    return bool(match) and match.group(2) == name and (match.group(1) is not None) == commented  # type: ignore[union-attr]


def _redacted_line(line: str) -> str:
    match = ASSIGNMENT.match(line)
    if not match or match.group(2) not in SECRET_NAMES:
        return line
    lead, name, value = match.group(1) or "", match.group(2), _unquote(match.group(3))
    if not value:
        return line
    if name in DSN_NAMES and not lead:
        return f"{name}={config.redact(name, value)}"
    return f"{lead}{name}=***"


def redacted_diff(before: str, after: str, label: str) -> str:
    diff = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"{label} (now)",
            tofile=f"{label} (after)",
            lineterm="",
            n=0,
        )
    )
    shown = diff[:2]
    for line in diff[2:]:
        if line.startswith(("+", "-", " ")):
            shown.append(line[0] + _redacted_line(line[1:]))
        else:
            shown.append(line)
    return "\n".join(shown)


def write_env(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
