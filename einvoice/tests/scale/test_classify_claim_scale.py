from __future__ import annotations

import pytest

from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.items._sql import _ARRIVAL_ORDER_SQL
from einvoice.tests.scale.claim_plan import assert_reads_only, buffers, claim_plan
from einvoice.tests.scale.conftest import ScaleDatabase, ScaleFactory
from einvoice.types import ItemState

pytestmark = pytest.mark.scale

CHUNK = 1_000
PENDING = 200_000
DRAINED = 100_000
CLAIM_INDEX = "idx_items_pending_claim"


@pytest.fixture
def scale(scale_db: ScaleFactory) -> ScaleDatabase:
    return scale_db(pending=PENDING)


def _finish(db: ScaleDatabase) -> None:
    with db.pool.connection() as conn:
        conn.execute(
            """
            UPDATE invoice_items
               SET state = 'DONE', final_source = 'tier1', processing_started_at = NULL
             WHERE state = 'PROCESSING'
            """
        )


@pytest.mark.parametrize("generic", [False, True], ids=["custom-plan", "generic-plan"])
def test_classify_claim_cost_is_flat(scale: ScaleDatabase, generic: bool) -> None:
    store = PostgresItemStore(scale.pool)
    first = claim_plan(scale, [ItemState.PENDING], _ARRIVAL_ORDER_SQL, CHUNK, generic=generic)
    assert_reads_only(first, CLAIM_INDEX, "classify", "at the start of a drain")

    for _ in range(DRAINED // CHUNK):
        assert len(store.claim_pending(CHUNK)) == CHUNK
        _finish(scale)

    last = claim_plan(scale, [ItemState.PENDING], _ARRIVAL_ORDER_SQL, CHUNK, generic=generic)
    assert_reads_only(last, CLAIM_INDEX, "classify", f"after {DRAINED:,} items drained")
    assert buffers(last) <= 2 * buffers(first), (
        f"the classify claim touched {buffers(last):,} shared buffers after {DRAINED:,} "
        f"items drained against {buffers(first):,} at the start"
    )
