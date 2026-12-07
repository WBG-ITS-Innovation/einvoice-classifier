from __future__ import annotations

from datetime import timedelta
from typing import Any

from einvoice.types import Item


class ItemStoreContractBase:
    def make_store(self) -> Any:
        raise NotImplementedError

    def backdate_claim(self, store: Any, item: Item, by: timedelta) -> None:
        raise NotImplementedError
