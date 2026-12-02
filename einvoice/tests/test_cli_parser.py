from __future__ import annotations

import argparse

import pytest

from einvoice import cli


def test_positive_int_rejects_zero() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=r"expected a positive integer, got '0'"):
        cli._positive_int("0")


def test_positive_int_rejects_a_negative_value() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=r"expected a positive integer, got '-5'"):
        cli._positive_int("-5")


def test_positive_int_rejects_non_numeric_text() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=r"expected a positive integer, got 'x'"):
        cli._positive_int("x")


def test_time_of_day_accepts_a_valid_slot() -> None:
    assert cli._time_of_day("03:30") == "03:30"


def test_time_of_day_rejects_an_out_of_range_value() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=r"expected HH:MM, got '25:99'"):
        cli._time_of_day("25:99")
