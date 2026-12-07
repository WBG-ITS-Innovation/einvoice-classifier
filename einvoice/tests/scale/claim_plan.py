from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from einvoice.adapters.postgres.items.claims import claim_candidates_sql
from einvoice.tests.scale.conftest import ScaleDatabase
from einvoice.types import ItemState

_EXPLAIN = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)"


def nodes(plan: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    yield plan
    for child in plan.get("Plans", ()):
        yield from nodes(child)


def claim_plan(
    db: ScaleDatabase,
    states: Sequence[ItemState],
    ordering: str,
    limit: int,
    *,
    generic: bool,
) -> Mapping[str, Any]:
    sql = claim_candidates_sql(states, ordering)
    with db.pool.connection() as conn:
        if generic:
            conn.execute("SET LOCAL plan_cache_mode = force_generic_plan")
            conn.execute(f"PREPARE claim AS {sql.replace('%s', '$1')}")
            row = conn.execute(f"{_EXPLAIN} EXECUTE claim({int(limit)})").fetchone()
            conn.execute("DEALLOCATE claim")
        else:
            row = conn.execute(f"{_EXPLAIN} {sql}", (limit,)).fetchone()
        conn.rollback()
    assert row is not None
    plan: Mapping[str, Any] = row[0][0]["Plan"]
    return plan


def buffers(plan: Mapping[str, Any]) -> int:
    return int(plan["Shared Hit Blocks"]) + int(plan["Shared Read Blocks"])


def assert_reads_only(plan: Mapping[str, Any], index: str, claim: str, when: str) -> None:
    indexes = {str(node["Index Name"]) for node in nodes(plan) if "Index Name" in node}
    assert indexes == {index}, f"the {claim} claim reads {sorted(indexes)} {when}"
    removed = sum(int(node.get("Rows Removed by Filter", 0)) for node in nodes(plan))
    assert removed == 0, f"the {claim} claim removed {removed:,} rows by filter {when}"
