from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from einvoice import config

if TYPE_CHECKING:
    from einvoice.ports import SpendStore

CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1

PERIOD_PATTERN = re.compile(r"\d{4}-(0[1-9]|1[0-2])")
DEFAULT_STALE_AFTER = timedelta(minutes=30)

EFFORTS = ("off", "low", "medium", "high")
MAX_TOKENS_PER_ITEM = 40
REPLY_OVERHEAD_TOKENS = 200
THINKING_TOKENS = 4000


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True)
class Prices:
    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    @classmethod
    def parse(cls, spec: str) -> Prices:
        parts = spec.split(",")
        try:
            values = [float(part) for part in parts]
        except ValueError:
            values = []
        if len(values) not in (2, 4) or min(values) < 0:
            raise ValueError(
                f"--price {spec!r} must be IN,OUT[,CACHE_READ,CACHE_WRITE]: "
                f"non-negative USD prices per million tokens"
            )
        return cls(*values)

    @property
    def read(self) -> float:
        return self.input * CACHE_READ_MULTIPLIER if self.cache_read is None else self.cache_read

    @property
    def write(self) -> float:
        return self.input * CACHE_WRITE_MULTIPLIER if self.cache_write is None else self.cache_write

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_write_tokens * self.write
            + usage.cache_read_tokens * self.read
        ) / 1e6


def reply_tokens(lines: int, effort: str) -> int:
    if effort not in EFFORTS:
        raise ValueError(f"effort {effort!r} is not one of {', '.join(EFFORTS)}")
    allowance = 0 if effort == "off" else THINKING_TOKENS
    return MAX_TOKENS_PER_ITEM * lines + REPLY_OVERHEAD_TOKENS + allowance


def worst_case(prices: Prices, *, system: str, user: str, max_tokens: int) -> float:
    return (
        len(system.encode("utf-8")) * max(prices.write, prices.input)
        + len(user.encode("utf-8")) * prices.input
        + max_tokens * prices.output
    ) / 1e6


def check_period(period: str) -> str:
    if not isinstance(period, str) or not PERIOD_PATTERN.fullmatch(period):
        raise ValueError(f"period {period!r} must be a UTC month written YYYY-MM")
    return period


def usd(amount: float, name: str) -> Decimal:
    value = Decimal(repr(float(amount)))
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {amount}")
    return value


def monthly_cap_from(settings: Mapping[str, str] | None = None) -> float | None:
    name = "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD"
    value = config.get(name, settings)
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} {value!r} must be a positive amount")
    return number


def utc_period(at: datetime) -> str:
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError(f"the spend clock must be timezone-aware, got {at!r}")
    return at.astimezone(UTC).strftime("%Y-%m")


def store_budget(
    store: SpendStore,
    *,
    cap_usd: float,
    stale_after: timedelta = DEFAULT_STALE_AFTER,
    clock: Callable[[], datetime],
) -> Callable[[float], AbstractContextManager[Callable[[float], None]]]:
    from einvoice.llm.provider import ProviderUnavailable

    if not cap_usd > 0:
        raise ValueError(f"cap_usd must be positive, got {cap_usd}")

    @contextmanager
    def budget(worst_usd: float):
        period = utc_period(clock())
        reservation = store.reserve(period, worst_usd, cap_usd=cap_usd, stale_after=stale_after)
        if reservation is None:
            raise ProviderUnavailable(
                f"a call reserving {worst_usd:.4f} USD would pass the monthly cap of "
                f"{cap_usd:.2f} USD for {period}"
            )
        settled = False

        def settle(actual_usd: float) -> None:
            nonlocal settled
            store.settle(reservation, actual_usd)
            settled = True
            total = store.spent(period)
            if total > cap_usd:
                print(
                    f"llm spend for {period} settled at {total:.4f} USD, "
                    f"past the monthly cap of {cap_usd:.2f} USD",
                    file=sys.stderr,
                )

        try:
            yield settle
        finally:
            if not settled:
                store.release(reservation)

    return budget
