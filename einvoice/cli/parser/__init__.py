from __future__ import annotations

import argparse

from einvoice.cli.parser import batch, export, models, ops, pipeline, reference, review
from einvoice.cli.parser.shared import (
    DEFAULT_LOCK_TIMEOUT,
    _aware_datetime,
    _confidence_range,
    _positive_float,
    _positive_int,
    _time_of_day,
)

__all__ = [
    "DEFAULT_LOCK_TIMEOUT",
    "_aware_datetime",
    "_confidence_range",
    "_positive_float",
    "_positive_int",
    "_time_of_day",
    "build_parser",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="einvoice")
    sub = parser.add_subparsers(dest="command", required=True)
    batch.register(sub)
    pipeline.register(sub)
    ops.register_report(sub)
    reference.register(sub)
    models.register(sub)
    review.register(sub)
    export.register(sub)
    ops.register_maintenance(sub)
    return parser
