from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from einvoice import config
from einvoice.llm.provider import LlmProvider
from einvoice.llm.spend import EFFORTS, Prices

PREFIX = "EINVOICE_TIER3_LLM_"
PROVIDERS = ("foundry",)


@dataclass(frozen=True)
class LlmSettings:
    provider: str
    endpoint: str
    model: str
    api_key: str = field(repr=False)
    concurrency: int
    lines_per_request: int
    effort: str
    timeout_seconds: float
    prices: Prices
    monthly_cap_usd: float


def _required(settings: Mapping[str, str], suffix: str) -> str:
    name = PREFIX + suffix
    value = config.get(name, settings)
    if not value:
        raise ValueError(f"{name} must be set for the LLM tier")
    return value


def _positive_int(settings: Mapping[str, str], suffix: str) -> int:
    name = PREFIX + suffix
    value = _required(settings, suffix)
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise ValueError(f"{name} {value!r} must be a positive integer")
    return number


def _positive_number(settings: Mapping[str, str], suffix: str, what: str) -> float:
    name = PREFIX + suffix
    value = _required(settings, suffix)
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} {value!r} must be a positive {what}")
    return number


def _prices(settings: Mapping[str, str]) -> Prices:
    name = PREFIX + "PRICES"
    spec = _required(settings, "PRICES")
    try:
        values = [float(part) for part in spec.split(",")]
    except ValueError:
        values = []
    if len(values) != 4 or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError(
            f"{name} {spec!r} must be IN,OUT,CACHE_READ,CACHE_WRITE: "
            f"four non-negative USD prices per million tokens"
        )
    return Prices(*values)


def llm_settings(settings: Mapping[str, str]) -> LlmSettings:
    provider = _required(settings, "PROVIDER")
    if provider not in PROVIDERS:
        raise ValueError(f"{PREFIX}PROVIDER {provider!r} is not one of {', '.join(PROVIDERS)}")
    effort = _required(settings, "EFFORT")
    if effort not in EFFORTS:
        raise ValueError(f"{PREFIX}EFFORT {effort!r} is not one of {', '.join(EFFORTS)}")
    return LlmSettings(
        provider=provider,
        endpoint=_required(settings, "ENDPOINT"),
        model=_required(settings, "MODEL"),
        api_key=_required(settings, "API_KEY"),
        concurrency=_positive_int(settings, "CONCURRENCY"),
        lines_per_request=_positive_int(settings, "LINES_PER_REQUEST"),
        effort=effort,
        timeout_seconds=_positive_number(settings, "TIMEOUT_SECONDS", "number"),
        prices=_prices(settings),
        monthly_cap_usd=_positive_number(settings, "MONTHLY_CAP_USD", "amount"),
    )


def provider_from(resolved: LlmSettings) -> LlmProvider:
    from einvoice.llm.foundry import FoundryProvider

    return FoundryProvider(
        endpoint=resolved.endpoint,
        model=resolved.model,
        api_key=resolved.api_key,
        effort=resolved.effort,
        timeout_seconds=resolved.timeout_seconds,
    )


def worst_case_seconds(resolved: LlmSettings) -> float:
    from einvoice.llm.foundry import worst_case_seconds as foundry_worst_case

    return foundry_worst_case(resolved.timeout_seconds)


def build_llm_provider(settings: Mapping[str, str]) -> LlmProvider:
    return provider_from(llm_settings(settings))
