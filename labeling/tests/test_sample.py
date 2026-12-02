import numpy
import pytest

from labeling.keys import KeyedItem
from labeling.sample import coverage, partition, stratified


def item(key, count=1):
    return KeyedItem(key=key, representative=key, raw_count=count)


def test_the_head_is_the_heaviest_keys():
    items = [item(f"k{i}", count=i) for i in range(1, 11)]
    head, tail = partition(items, head_size=3)
    assert [i.raw_count for i in head] == [10, 9, 8]
    assert len(tail) == 7


def test_the_head_reports_the_coverage_it_buys():
    items = [item("a", count=90), item("b", count=10)]
    head, _ = partition(items, head_size=1)
    assert coverage(head, items) == pytest.approx(0.9)


def test_a_head_larger_than_the_corpus_takes_all_of_it():
    items = [item("a", count=2)]
    head, tail = partition(items, head_size=50)
    assert len(head) == 1 and tail == []


def test_stratified_sampling_takes_one_per_group_before_any_second():
    items = [item(f"k{i}") for i in range(100)]
    groups = numpy.array([0] * 91 + list(range(1, 10)))
    picked = stratified(items, groups, size=10, seed=0)
    chosen = {int(groups[items.index(p)]) for p in picked}
    assert chosen == set(range(10))


def test_sampling_is_deterministic_under_a_seed():
    items = [item(f"k{i}") for i in range(100)]
    groups = numpy.arange(100)
    assert stratified(items, groups, 10, seed=7) == stratified(items, groups, 10, seed=7)


def test_a_different_seed_gives_a_different_sample():
    items = [item(f"k{i}") for i in range(100)]
    groups = numpy.zeros(100, dtype=int)
    assert stratified(items, groups, 10, seed=1) != stratified(items, groups, 10, seed=2)


def test_asking_for_more_than_exists_returns_everything_once():
    items = [item(f"k{i}") for i in range(5)]
    picked = stratified(items, numpy.arange(5), size=50, seed=0)
    assert sorted(p.key for p in picked) == [f"k{i}" for i in range(5)]


def test_groups_must_line_up_with_items():
    with pytest.raises(ValueError, match="one group per item"):
        stratified([item("a")], numpy.array([0, 1]), size=1, seed=0)
