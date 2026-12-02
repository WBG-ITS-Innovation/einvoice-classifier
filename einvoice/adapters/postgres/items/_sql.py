from __future__ import annotations

from einvoice.types import TERMINAL_STATES, ItemState

_ARRIVAL_ORDER_SQL = "arrived_at ASC"

_ORDER_BY_SQL: dict[str | None, str] = {
    "line_value DESC": "line_value DESC NULLS FIRST",
    "line_value ASC": "line_value ASC NULLS LAST",
}

_TERMINAL_STATES_SQL = ", ".join(
    f"'{state.value}'" for state in ItemState if state in TERMINAL_STATES
)

_OWED_NEW_SQL = "i.exported_at IS NULL"

_OWED_REVIEW_SQL = "i.reviewed_at > i.exported_at"

_OWES_A_SINK_SQL = f"""
    i.finalized_at IS NOT NULL
    AND (({_OWED_NEW_SQL}) OR (i.reviewed_at IS NOT NULL AND {_OWED_REVIEW_SQL}))
"""

_PENDING_REVIEW_SQL = """
    i.state = 'REVIEWED'
    AND NOT EXISTS (SELECT 1 FROM reviewed_examples e WHERE e.item_id = i.id)
"""

_PURGE_CANDIDATES_SQL = f"""
    SELECT i.id FROM invoice_items i
     WHERE i.state = ANY(%s::item_state[])
       AND COALESCE(i.finalized_at, i.arrived_at) < %s
       AND NOT ({_OWES_A_SINK_SQL})
     ORDER BY COALESCE(i.finalized_at, i.arrived_at)
     LIMIT %s
"""  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter

_PURGE_RETAINED_SQL = f"""
    SELECT count(*) FROM invoice_items i
     WHERE i.state = ANY(%s::item_state[])
       AND COALESCE(i.finalized_at, i.arrived_at) < %s
       AND ({_OWES_A_SINK_SQL})
"""  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter

_OWED_NEW_BRANCH_SQL = f"""
    FROM invoice_items i
     WHERE {_OWED_NEW_SQL}
       AND i.state IN ({_TERMINAL_STATES_SQL})
       AND i.finalized_at IS NOT NULL
"""

_OWED_REVIEW_BRANCH_SQL = f"""
    FROM invoice_items i
     WHERE {_OWED_REVIEW_SQL}
       AND i.state IN ({_TERMINAL_STATES_SQL})
       AND i.finalized_at IS NOT NULL
"""

_EXPORT_CURSOR_SQL = "AND (i.finalized_at, i.id) > (%(after_at)s, %(after_id)s::uuid)"


def _owed_sql(cursor: str) -> str:
    return f"""
    SELECT * FROM (
        (SELECT i.*, 0 AS owed_branch, i.exported_at AS owed_at
         {_OWED_REVIEW_BRANCH_SQL}
          ORDER BY i.exported_at, i.id
          LIMIT %(limit)s)
        UNION ALL
        (SELECT i.*, 1 AS owed_branch, i.finalized_at AS owed_at
         {_OWED_NEW_BRANCH_SQL}
           {cursor}
          ORDER BY i.finalized_at, i.id
          LIMIT %(limit)s)
    ) owed
     ORDER BY owed_branch, owed_at, id
     LIMIT %(limit)s
"""  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter


_UNEXPORTED_SQL = _owed_sql("")

_UNEXPORTED_AFTER_SQL = _owed_sql(_EXPORT_CURSOR_SQL)

_HAS_UNEXPORTED_SQL = f"""
    SELECT EXISTS (SELECT 1 FROM (SELECT i.id {_OWED_NEW_BRANCH_SQL}
                                   ORDER BY i.finalized_at, i.id
                                   LIMIT 1) owed)
        OR EXISTS (SELECT 1 FROM (SELECT i.id {_OWED_REVIEW_BRANCH_SQL}
                                   ORDER BY i.exported_at, i.id
                                   LIMIT 1) owed)
"""  # noqa: S608 - interpolates module SQL constants and ItemState values


_CATEGORY_REVIEW_SQL = """
    UPDATE invoice_items
       SET reviewed_category = %s,
           reviewed_by = %s,
           reviewed_at = %s,
           reviewer_note = %s,
           out_of_scope_reason = CASE
               WHEN state = 'OUT_OF_SCOPE' AND reviewed_at IS NOT NULL AND reviewed_category IS NULL
               THEN NULL
               ELSE out_of_scope_reason
           END,
           state = 'REVIEWED'
     WHERE invoice_id = %s AND line_no = %s
       AND state = ANY(%s::item_state[])
"""

_OUT_OF_SCOPE_REVIEW_SQL = """
    UPDATE invoice_items
       SET out_of_scope_reason = %s,
           reviewed_category = NULL,
           reviewed_by = %s,
           reviewed_at = %s,
           reviewer_note = %s,
           state = 'OUT_OF_SCOPE'
     WHERE invoice_id = %s AND line_no = %s
       AND state = ANY(%s::item_state[])
"""
