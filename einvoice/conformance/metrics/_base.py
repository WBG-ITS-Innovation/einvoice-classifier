from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any


class MetricsStoreContractBase:
    def make_store(self) -> Any:
        raise NotImplementedError

    def make_spend_metrics(self, now: Callable[[], datetime]) -> Any:
        raise NotImplementedError

    def backdate_predictions(self, store: Any, item: Any, by: timedelta) -> None:
        raise NotImplementedError
