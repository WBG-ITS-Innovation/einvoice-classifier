from __future__ import annotations

import argparse
from datetime import datetime

from einvoice.cascade import CacheMode
from einvoice.cli.common import _env_default


def _confidence_range(raw: str) -> tuple[float, float]:
    try:
        low, high = (float(part) for part in raw.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected 'low,high' with two floats, got {raw!r}"
        ) from None
    if not (0.0 <= low <= high <= 1.0):
        raise argparse.ArgumentTypeError(f"expected 0 <= low <= high <= 1, got {raw!r}")
    return low, high


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {raw!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {raw!r}")
    return value


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {raw!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {raw!r}")
    return value


def _time_of_day(raw: str) -> str:
    try:
        datetime.strptime(raw, "%H:%M")  # noqa: DTZ007 - validates a wall-clock HH:MM; no date is kept
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected HH:MM, got {raw!r}") from None
    return raw


def _aware_datetime(raw: str) -> datetime:
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an ISO 8601 datetime, got {raw!r}") from None
    if value.tzinfo is None:
        raise argparse.ArgumentTypeError(
            f"expected a timezone-aware datetime (cached_at is TIMESTAMPTZ), got {raw!r}"
        )
    return value


DEFAULT_LOCK_TIMEOUT = 300.0


def add_dsn(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dsn",
        default=None,
        help="database connection string; defaults to the EINVOICE_DSN environment variable",
    )


def add_lock_timeout(parser: argparse.ArgumentParser, *, what: str) -> None:
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=DEFAULT_LOCK_TIMEOUT,
        help=f"seconds to wait for {what} before refusing",
    )


def add_strict_unknown_value(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--strict-unknown-value",
        action="store_true",
        help="hold items with no usable line value to the policy's "
        "highest-value band instead of its unknown_value_band",
    )


def add_cascade_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-mode",
        default=_env_default("EINVOICE_CACHE_MODE"),
        choices=[mode.value for mode in CacheMode],
        help="which halves of the cache are live; 'off' classifies every item, "
        "'write_only' refreshes entries without serving them",
    )
    for tier in (1, 2, 3):
        parser.add_argument(
            f"--tier{tier}-confidence",
            type=_confidence_range,
            default=(0.0, 1.0),
            metavar="LO,HI",
            help=f"confidence range for the tier-{tier} stub",
        )
    parser.add_argument(
        "--no-tier3",
        action="store_true",
        help="omit tier 3, so escalating items land in AWAITING_TIER3 for "
        "the tier-3 job to drain later",
    )
    parser.add_argument(
        "--tier1-model",
        default=_env_default("EINVOICE_TIER1_MODEL"),
        help="path to a tier-1 model bundle; omitted runs the placeholder classifier",
    )
    parser.add_argument(
        "--tier2-index",
        default=None,
        help="path to a tier-2 index directory; defaults to EINVOICE_TIER2_INDEX, "
        "and unset either way runs the placeholder classifier",
    )
    parser.add_argument(
        "--embedding-model",
        default=_env_default("EINVOICE_EMBEDDING_MODEL"),
        help="path to the embedding artifact the index was built against; "
        "required with --tier2-index",
    )
    parser.add_argument("--no-tier2", action="store_true", help="run tier 1 alone, with no tier 2")
    parser.add_argument(
        "--tier3-model",
        default=None,
        help="path to a tier-3 model directory; defaults to EINVOICE_TIER3_MODEL, "
        "and unset either way runs the placeholder classifier",
    )
    parser.add_argument(
        "--intake-rules",
        default=_env_default("EINVOICE_INTAKE_RULES"),
        help="intake rules file labelling template families before the cache; "
        "omitted runs no rules",
    )
    add_strict_unknown_value(parser)
    parser.add_argument("--seed", type=int, default=0)
