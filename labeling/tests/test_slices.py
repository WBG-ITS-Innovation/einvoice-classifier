import numpy
import pytest

from labeling.keys import KeyedItem
from labeling.slices import check_group_disjoint, nearest, nested_slices, withhold

ITEMS = [KeyedItem(f"k{i}", f"item {i}", 1) for i in range(10)]
GROUPS = {f"k{i}": i // 2 for i in range(10)}


def test_withhold_drops_withheld_keys_and_their_whole_group():
    kept = withhold(ITEMS, GROUPS, {"k0"})
    assert {i.key for i in kept} == {f"k{i}" for i in range(2, 10)}


def test_withhold_refuses_an_item_with_no_group():
    with pytest.raises(ValueError, match="k9"):
        withhold(ITEMS, {k: g for k, g in GROUPS.items() if k != "k9"}, set())


def test_withhold_refuses_a_withheld_key_with_no_group():
    with pytest.raises(ValueError, match="k99"):
        withhold(ITEMS, GROUPS, {"k99"})


def test_nested_slices_are_prefixes_of_one_draw():
    small, large = nested_slices(ITEMS, GROUPS, [2, 5], seed=0)
    assert len(small) == 2 and len(large) == 5
    assert [i.key for i in small] == [i.key for i in large][:2]


def test_nested_slices_take_one_per_group_before_a_second():
    (five,) = nested_slices(ITEMS, GROUPS, [5], seed=0)
    assert len({GROUPS[i.key] for i in five}) == 5


def test_check_group_disjoint_names_the_shared_group():
    with pytest.raises(ValueError, match="group 0"):
        check_group_disjoint({"k0"}, {"k1"}, GROUPS)


def test_check_group_disjoint_passes_when_no_group_is_shared():
    check_group_disjoint({"k0"}, {"k2"}, GROUPS)


def test_check_group_disjoint_refuses_an_a_key_with_no_group():
    with pytest.raises(ValueError, match="k99"):
        check_group_disjoint({"k99"}, {"k1"}, GROUPS)


def test_check_group_disjoint_refuses_a_b_key_with_no_group():
    with pytest.raises(ValueError, match="k99"):
        check_group_disjoint({"k0"}, {"k99"}, GROUPS)


def _unit(rows):
    vectors = numpy.asarray(rows, dtype=numpy.float32)
    return vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)


def test_nearest_finds_the_most_similar_row_across_chunks():
    query = _unit([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    against = _unit([[0, 1, 0.1], [1, 0.2, 0], [0, 0.1, 1], [0, 1, 0.5]])
    index, similarity = nearest(query, against, chunk=2)
    assert list(index) == [1, 0, 2]
    assert similarity == pytest.approx(numpy.sum(query * against[index], axis=1))


def test_nearest_refuses_an_empty_comparison_set():
    with pytest.raises(ValueError, match="nothing to compare against"):
        nearest(_unit([[1, 0]]), numpy.empty((0, 2), dtype=numpy.float32))
