import dataclasses
from datetime import UTC, datetime

import pytest

from einvoice.cache import CachedResult, InMemoryCache
from einvoice.conformance import CacheContract
from einvoice.ports import CacheFilter

_NORM = "norm-a"


class TestInMemoryCache(CacheContract):
    def make_cache(self):
        return InMemoryCache()


def _entry(**overrides):
    defaults = {
        "category": "alimentos",
        "confidence": 0.62,
        "source_tier": "tier1",
        "context_fingerprint": None,
        "model_versions": {"tier1": "stub-1"},
        "taxonomy_version": "v1",
        "cached_at": datetime(2026, 8, 12, tzinfo=UTC),
    }
    return CachedResult(**{**defaults, **overrides})


def test_lookup_returns_none_for_an_unknown_key():
    assert InMemoryCache().lookup("aceite de oliva", normalization=_NORM) is None


def test_put_then_lookup_round_trips():
    cache = InMemoryCache()
    entry = _entry()

    cache.put("aceite de oliva", entry, normalization=_NORM)

    assert cache.lookup("aceite de oliva", normalization=_NORM) == entry


def test_the_context_fingerprint_is_not_part_of_the_key():
    cache = InMemoryCache()
    cache.put("aceite de oliva", _entry(context_fingerprint="abc"), normalization=_NORM)

    assert cache.lookup("aceite de oliva", normalization=_NORM) is not None


def test_put_overwrites_in_place():
    cache = InMemoryCache()
    cache.put("aceite", _entry(confidence=0.62, source_tier="tier1"), normalization=_NORM)

    cache.put("aceite", _entry(confidence=0.88, source_tier="tier2"), normalization=_NORM)

    entry = cache.lookup("aceite", normalization=_NORM)
    assert entry.confidence == 0.88
    assert entry.source_tier == "tier2"
    assert len(cache) == 1


def test_entry_carries_the_lineage_of_the_answer():
    cache = InMemoryCache()
    cache.put(
        "aceite",
        _entry(model_versions={"tier2": "stub-2"}, taxonomy_version="v1"),
        normalization=_NORM,
    )

    entry = cache.lookup("aceite", normalization=_NORM)
    assert entry.model_versions == {"tier2": "stub-2"}
    assert entry.taxonomy_version == "v1"


def test_context_fingerprint_is_stored_when_present():
    cache = InMemoryCache()
    cache.put("aceite", _entry(source_tier="tier3", context_fingerprint="abc"), normalization=_NORM)

    assert cache.lookup("aceite", normalization=_NORM).context_fingerprint == "abc"


def test_invalidate_all_clears_everything_and_reports_the_count():
    cache = InMemoryCache()
    cache.put("a", _entry(), normalization=_NORM)
    cache.put("b", _entry(), normalization=_NORM)

    removed = cache.invalidate()

    assert removed == 2
    assert len(cache) == 0


def test_invalidate_with_a_filter_removes_only_matches():
    cache = InMemoryCache()
    cache.put("a", _entry(source_tier="tier1"), normalization=_NORM)
    cache.put("b", _entry(source_tier="tier3"), normalization=_NORM)

    removed = cache.invalidate(CacheFilter(source_tier="tier3"))

    assert removed == 1
    assert cache.lookup("a", normalization=_NORM) is not None
    assert cache.lookup("b", normalization=_NORM) is None


def test_cached_result_is_frozen():
    entry = _entry()

    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.confidence = 0.99


def test_entry_records_the_keys_its_fingerprint_covers():
    cache = InMemoryCache()
    cache.put(
        "aceite",
        _entry(
            source_tier="tier3",
            context_fingerprint="abc",
            context_keys=("seller_activity_code",),
        ),
        normalization=_NORM,
    )

    assert cache.lookup("aceite", normalization=_NORM).context_keys == ("seller_activity_code",)


def test_context_keys_defaults_to_empty_for_context_independent_entries():
    assert _entry().context_keys == ()


def test_no_context_values_are_stored_only_key_names():
    entry = _entry(context_keys=("seller_activity_code",), context_fingerprint="abc")

    assert "4711" not in repr(entry)
