import pytest

from labeling.allocation import allocate

BIG = 10_000


def test_extra_slots_follow_the_counts():
    allocation = allocate({"a": 75, "b": 25}, {"a": BIG, "b": BIG}, size=8, floor=0)
    assert allocation.quotas == {"a": 6, "b": 2}


def test_floor_is_given_before_proportion():
    allocation = allocate({"a": 99, "b": 1}, {"a": 100, "b": 100}, size=30, floor=10)
    assert allocation.quotas == {"a": 20, "b": 10}


def test_a_stratum_short_of_its_floor_gives_all_it_has_and_the_rest_moves_on():
    allocation = allocate({"a": 50, "b": 50}, {"a": 100, "b": 3}, size=30, floor=10)
    assert allocation.quotas == {"a": 27, "b": 3}


def test_an_empty_stratum_gets_nothing_and_a_zero_count_waits_for_everyone_else():
    allocation = allocate({"a": 10, "b": 0, "c": 5}, {"a": 2, "b": 5, "c": 0}, size=6, floor=1)
    assert allocation.quotas == {"a": 2, "b": 4, "c": 0}


def test_quotas_sum_to_the_size():
    counts = {f"s{i}": (i * 37) % 101 + 1 for i in range(80)}
    available = {f"s{i}": (i * 53) % 400 for i in range(80)}
    for size in (790, 2000, 9000):
        assert sum(allocate(counts, available, size, floor=10).quotas.values()) == size


def test_no_quota_shrinks_as_the_size_grows():
    counts, available = {"a": 6, "b": 6, "c": 2}, {"a": BIG, "b": BIG, "c": BIG}
    previous = allocate(counts, available, 1, floor=0).quotas
    for size in range(2, 40):
        current = allocate(counts, available, size, floor=0).quotas
        shrunk = [s for s in current if current[s] < previous[s]]
        assert not shrunk, f"size {size} took a slot from {shrunk}"
        previous = current


def test_refuses_a_size_below_the_reserved_floor():
    with pytest.raises(ValueError, match="size 15 is below the 20 slots a floor of 10 reserves"):
        allocate({"a": 1, "b": 1}, {"a": 50, "b": 50}, 15, floor=10)


def test_refuses_a_size_above_every_key():
    with pytest.raises(ValueError, match="size 101 exceeds the 100 keys available"):
        allocate({"a": 1, "b": 1}, {"a": 50, "b": 50}, 101, floor=0)


def test_refuses_a_stratum_the_counts_do_not_name():
    with pytest.raises(ValueError, match="stratum 'z' has keys but no count"):
        allocate({"a": 1}, {"a": 5, "z": 5}, 3, floor=0)


def test_inclusion_probability():
    allocation = allocate({"a": 1, "b": 1}, {"a": 40, "b": 10}, 10, floor=5)
    assert allocation.inclusion_probability("a") == 5 / 40
    assert allocation.inclusion_probability("b") == 5 / 10


def test_a_zero_count_stratum_is_deferred_while_a_positive_one_is_eligible():
    allocation = allocate({"a": 1, "b": 0}, {"a": 100, "b": 100}, 4, floor=0)
    assert allocation.quotas == {"a": 4, "b": 0}
