import json

import pytest

from labeling.aws_bedrock import Usage
from labeling.spend import BudgetExceeded, Prices, SpendLedger, worst_case


def test_cost_bills_cache_writes_at_1_25x_and_reads_at_0_1x_of_input():
    prices = Prices(input=0.10, output=0.50)
    usage = Usage(
        input_tokens=1000, output_tokens=2000, cache_read_tokens=10_000, cache_write_tokens=4000
    )
    assert prices.cost(usage) == pytest.approx(
        (1000 * 0.10 + 2000 * 0.50 + 10_000 * 0.01 + 4000 * 0.125) / 1e6
    )


def test_prices_parse_input_and_output_per_million_tokens():
    assert Prices.parse("0.1,0.5") == Prices(input=0.1, output=0.5)


@pytest.mark.parametrize("spec", ["0.1", "a,b", "-1,0.5", "0.1,0.5,9", "1,2,3,4,5", "1,2,-0.1,3"])
def test_prices_refuse_anything_but_two_or_four_non_negative_numbers(spec):
    with pytest.raises(ValueError, match=r"IN,OUT\[,CACHE_READ,CACHE_WRITE\]"):
        Prices.parse(spec)


def test_prices_parse_a_model_s_own_cache_prices():
    assert Prices.parse("2.2,11,0.11,2.75") == Prices(
        input=2.2, output=11, cache_read=0.11, cache_write=2.75
    )


def test_cost_bills_cache_tokens_at_the_model_s_own_cache_prices_when_given():
    prices = Prices(input=2.2, output=11, cache_read=0.11, cache_write=2.75)
    usage = Usage(
        input_tokens=1000, output_tokens=200, cache_read_tokens=10_000, cache_write_tokens=4000
    )
    assert prices.cost(usage) == pytest.approx(
        (1000 * 2.2 + 200 * 11 + 10_000 * 0.11 + 4000 * 2.75) / 1e6
    )


def test_worst_case_prices_the_prefix_at_the_model_s_own_cache_write_price():
    prices = Prices(input=1.0, output=2.0, cache_read=0.1, cache_write=3.0)
    assert worst_case(prices, system="ab", user="c", max_tokens=10) == pytest.approx(
        (2 * 3.0 + 1 * 1.0 + 10 * 2.0) / 1e6
    )


def test_worst_case_never_prices_the_prefix_below_its_input_price():
    prices = Prices(input=1.0, output=2.0, cache_read=0.1, cache_write=0.5)
    assert worst_case(prices, system="ab", user="c", max_tokens=10) == pytest.approx(
        (2 * 1.0 + 1 * 1.0 + 10 * 2.0) / 1e6
    )


def test_worst_case_counts_a_byte_as_a_token_and_the_prefix_as_a_cache_write():
    prices = Prices(input=0.10, output=0.50)
    estimate = worst_case(prices, system="ab", user="ñ", max_tokens=10)
    assert estimate == pytest.approx((2 * 0.10 * 1.25 + 2 * 0.10 + 10 * 0.50) / 1e6)


def test_a_new_ledger_has_spent_nothing(tmp_path):
    assert SpendLedger(tmp_path / "spend.json", cap_usd=10).spent == 0.0


def test_spend_persists_across_ledgers_on_the_same_file(tmp_path):
    path = tmp_path / "spend.json"
    SpendLedger(path, cap_usd=10).record("run-a", 1.5)
    ledger = SpendLedger(path, cap_usd=10)
    ledger.record("run-b", 2.0)
    assert ledger.spent == pytest.approx(3.5)
    stored = json.loads(path.read_text())
    assert stored["by_run"] == {"run-a": pytest.approx(1.5), "run-b": pytest.approx(2.0)}
    assert stored["calls"] == 2


def test_check_allows_a_call_that_lands_exactly_on_the_cap(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=1.0)
    ledger.record("run-a", 0.75)
    ledger.check(0.25)


def test_check_refuses_a_call_whose_worst_case_crosses_the_cap(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=1.0)
    ledger.record("run-a", 0.75)
    with pytest.raises(BudgetExceeded, match=r"\$0\.7500 spent of the \$1\.00 cap"):
        ledger.check(0.26)


def test_a_cap_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        SpendLedger(tmp_path / "spend.json", cap_usd=0)


def test_a_reservation_counts_against_the_cap_until_it_is_settled(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=1.0)
    ledger.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        ledger.reserve(0.6)
    ledger.settle("run", reserved_usd=0.6, cost_usd=0.1)
    ledger.reserve(0.6)
    assert ledger.spent == pytest.approx(0.1)


def test_a_released_reservation_frees_its_share_and_records_nothing(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=1.0)
    ledger.reserve(0.9)
    ledger.release(0.9)
    ledger.reserve(0.9)
    assert ledger.spent == 0.0


def test_concurrent_reservations_never_let_settled_spend_cross_the_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    ledger = SpendLedger(tmp_path / "spend.json", cap_usd=1.0)

    def call(_):
        try:
            ledger.reserve(0.03)
        except BudgetExceeded:
            return 0
        ledger.settle("run", reserved_usd=0.03, cost_usd=0.03)
        return 1

    with ThreadPoolExecutor(16) as pool:
        sent = sum(pool.map(call, range(200)))
    assert sent == 33
    assert ledger.spent <= 1.0
    assert SpendLedger(tmp_path / "spend.json", cap_usd=1.0).spent == pytest.approx(ledger.spent)
