from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.items._sql import _ORDER_BY_SQL
from einvoice.tests.scale.claim_plan import assert_reads_only, buffers, claim_plan
from einvoice.tests.scale.conftest import ScaleDatabase, ScaleFactory
from einvoice.types import ItemState

pytestmark = pytest.mark.scale

CHUNK = 200
DRAINED = 100_000
ORDER_BY = "line_value DESC"
QUEUE_INDEX = "idx_items_tier3_queue"


@pytest.fixture
def scale(scale_db: ScaleFactory) -> ScaleDatabase:
    return scale_db()


def _plan(db: ScaleDatabase, *, generic: bool) -> Mapping[str, Any]:
    return claim_plan(
        db, [ItemState.AWAITING_TIER3], _ORDER_BY_SQL[ORDER_BY], CHUNK, generic=generic
    )


def _finish(db: ScaleDatabase) -> None:
    with db.pool.connection() as conn:
        conn.execute(
            """
            UPDATE invoice_items
               SET state = 'DONE', final_source = 'tier3', processing_started_at = NULL
             WHERE state = 'TIER3_PROCESSING'
            """
        )


@pytest.mark.parametrize("generic", [False, True], ids=["custom-plan", "generic-plan"])
def test_tier3_claim_cost_is_flat(scale: ScaleDatabase, generic: bool) -> None:
    store = PostgresItemStore(scale.pool)
    first = _plan(scale, generic=generic)
    assert_reads_only(first, QUEUE_INDEX, "tier-3", "at the start of a drain")

    for _ in range(DRAINED // CHUNK):
        claimed = store.claim_pending(CHUNK, states=[ItemState.AWAITING_TIER3], order_by=ORDER_BY)
        assert len(claimed) == CHUNK
        _finish(scale)

    last = _plan(scale, generic=generic)
    assert_reads_only(last, QUEUE_INDEX, "tier-3", f"after {DRAINED:,} items drained")
    assert buffers(last) <= 2 * buffers(first), (
        f"the tier-3 claim touched {buffers(last):,} shared buffers after {DRAINED:,} "
        f"items drained against {buffers(first):,} at the start"
    )
