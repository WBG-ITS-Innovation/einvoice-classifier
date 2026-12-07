import numpy
import pytest

from labeling.cluster import group, group_reference


def unit(rows):
    v = numpy.asarray(rows, dtype=numpy.float32)
    return v / numpy.linalg.norm(v, axis=1, keepdims=True)


def test_identical_vectors_share_a_group():
    v = unit([[1, 0], [1, 0], [0, 1]])
    ids = group(v, threshold=0.99)
    assert ids[0] == ids[1] != ids[2]


def test_a_high_threshold_separates_everything():
    v = unit([[1, 0], [0.99, 0.14], [0, 1]])
    assert len(set(group(v, threshold=0.9999).tolist())) == 3


def test_grouping_never_chains():
    v = unit([[1, 0], [0.93, 0.37], [0.74, 0.67]])
    ids = group(v, threshold=0.9)
    assert ids[0] != ids[2]


def test_every_row_gets_exactly_one_group():
    v = unit(numpy.random.default_rng(0).normal(size=(50, 8)))
    ids = group(v, threshold=0.8)
    assert ids.shape == (50,)
    assert (ids >= 0).all()


def test_a_leader_joins_its_own_group_even_below_threshold():
    v = numpy.asarray([[0.5, 0.0]], dtype=numpy.float32)
    assert group(v, threshold=1.0).tolist() == [0]


def test_exact_duplicates_group_at_threshold_one():
    v = unit([[1, 0], [1, 0], [0, 1]])
    ids = group(v, threshold=1.0)
    assert ids[0] == ids[1] != ids[2]
    assert (ids >= 0).all()


@pytest.mark.parametrize("threshold", [1.5, 90.0, -2.0])
def test_a_threshold_outside_cosine_range_is_refused(threshold):
    with pytest.raises(ValueError, match="cosine similarity"):
        group(unit([[1, 0]]), threshold=threshold)


def _unit(n, dim, seed):
    rng = numpy.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype(numpy.float32)
    return v / numpy.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("n", [1, 2, 300, 900, 2500])
@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.6, 0.9, 1.0])
@pytest.mark.parametrize("chunk_size", [7, 64, 512, 4096])
def test_chunking_changes_nothing(n, threshold, chunk_size):
    v = _unit(n, 16, seed=n)
    expected = group_reference(v, threshold)
    assert numpy.array_equal(group(v, threshold, chunk_size=chunk_size, leader_tile=97), expected)


def test_the_equivalence_corpus_actually_forms_groups():
    v = _unit(900, 16, seed=900)
    ids = group_reference(v, 0.3)
    assert len(set(ids.tolist())) < 900


@pytest.mark.parametrize("seed", range(8))
def test_a_duplicate_across_the_default_chunk_boundary_groups_with_its_twin(seed):
    rng = numpy.random.default_rng(seed)
    v = rng.normal(size=(2050, 384)).astype(numpy.float32)
    v /= numpy.linalg.norm(v, axis=1, keepdims=True)
    v[2049] = v[0]
    ids = group(v, threshold=1.0)
    assert ids[2049] == ids[0]
    assert numpy.array_equal(ids, group_reference(v, threshold=1.0))
