from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from einvoice.ports import AuditLog


def _record_quietly(audit: AuditLog, kind: str, payload: dict[str, Any]) -> None:
    try:
        audit.record(kind, payload)
    except Exception as exc:  # noqa: BLE001 - no audit failure may reach the caller
        print(f"warning: could not record {kind}: {exc}", file=sys.stderr)
