from __future__ import annotations

from einvoice.ports import StoreCapabilities

MEMORY_CAPABILITIES = StoreCapabilities(
    atomic_multi_entity_write=True,
    ordered_claim=True,
    analytical_queries=False,
)
