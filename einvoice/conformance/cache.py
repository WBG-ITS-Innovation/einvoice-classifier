from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from einvoice.cache import CachedResult
from einvoice.ports import CacheFilter

_NORM = "norm-a"


_UNSET = object()


def _cached(
    category: str = "alimentos",
    *,
    confidence: float = 0.9,
    source_tier: str = "tier1",
    taxonomy_version: str = "v1",
    keys: Iterable[str] = (),
    cached_at: Any = _UNSET,
) -> CachedResult:
    if cached_at is _UNSET:
        cached_at = datetime.now(UTC)
    return CachedResult(
        category=category,
        confidence=confidence,
        source_tier=source_tier,
        context_fingerprint="abc123" if keys else None,
        context_keys=tuple(keys),
        model_versions={"tier1": "stub-1"},
        taxonomy_version=taxonomy_version,
        cached_at=cached_at,
    )


class CacheContract:
    def make_cache(self) -> Any:
        raise NotImplementedError

    def test_a_miss_is_not_an_error(self) -> None:
        assert self.make_cache().lookup("nunca visto", normalization=_NORM) is None

    def test_an_entry_round_trips(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos", keys=("actividad",)), normalization=_NORM)

        entry = cache.lookup("aceite", normalization=_NORM)
        assert (entry.category, entry.source_tier) == ("alimentos", "tier1")
        assert entry.context_keys == ("actividad",)
        assert entry.model_versions == {"tier1": "stub-1"}

    def test_put_overwrites_the_same_key(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization=_NORM)
        cache.put("aceite", _cached("bebidas"), normalization=_NORM)

        assert cache.lookup("aceite", normalization=_NORM).category == "bebidas"

    def test_lookup_does_not_judge_an_entry(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos", confidence=0.01), normalization=_NORM)

        assert cache.lookup("aceite", normalization=_NORM) is not None

    def test_invalidate_all_removes_everything(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos"), normalization=_NORM)
        cache.put("b", _cached("bebidas"), normalization=_NORM)

        assert cache.invalidate() == 2
        assert cache.lookup("a", normalization=_NORM) is None

    def test_invalidate_by_source_tier(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos", source_tier="tier1"), normalization=_NORM)
        cache.put("b", _cached("bebidas", source_tier="tier3"), normalization=_NORM)

        assert cache.invalidate(CacheFilter(source_tier="tier3")) == 1
        assert cache.lookup("a", normalization=_NORM) is not None
        assert cache.lookup("b", normalization=_NORM) is None

    def test_invalidate_by_taxonomy_version(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos", taxonomy_version="v1"), normalization=_NORM)
        cache.put("b", _cached("bebidas", taxonomy_version="v2"), normalization=_NORM)

        assert cache.invalidate(CacheFilter(taxonomy_version="v1")) == 1
        assert cache.lookup("b", normalization=_NORM) is not None

    def test_invalidate_by_age(self) -> None:
        cache = self.make_cache()
        old = datetime(2020, 1, 1, tzinfo=UTC)
        cache.put("a", _cached("alimentos", cached_at=old), normalization=_NORM)
        cache.put("b", _cached("bebidas", cached_at=datetime.now(UTC)), normalization=_NORM)

        assert cache.invalidate(CacheFilter(cached_before=datetime(2021, 1, 1, tzinfo=UTC))) == 1
        assert cache.lookup("b", normalization=_NORM) is not None

    def test_invalidate_by_age_leaves_an_entry_with_no_timestamp(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos", cached_at=None), normalization=_NORM)
        cache.put(
            "b", _cached("bebidas", cached_at=datetime(2020, 1, 1, tzinfo=UTC)), normalization=_NORM
        )

        removed = cache.invalidate(CacheFilter(cached_before=datetime(2021, 1, 1, tzinfo=UTC)))

        assert removed == 1
        assert cache.lookup("a", normalization=_NORM) is not None
        assert cache.lookup("b", normalization=_NORM) is None

    def test_invalidate_combines_conditions_conjunctively(self) -> None:
        cache = self.make_cache()
        cache.put(
            "a",
            _cached("alimentos", source_tier="tier1", taxonomy_version="v1"),
            normalization=_NORM,
        )
        cache.put(
            "b", _cached("bebidas", source_tier="tier1", taxonomy_version="v2"), normalization=_NORM
        )

        removed = cache.invalidate(CacheFilter(source_tier="tier1", taxonomy_version="v2"))

        assert removed == 1
        assert cache.lookup("a", normalization=_NORM) is not None

    def test_invalidate_matching_nothing_removes_nothing(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos", source_tier="tier1"), normalization=_NORM)

        assert cache.invalidate(CacheFilter(source_tier="tier3")) == 0
        assert cache.lookup("a", normalization=_NORM) is not None

    def test_invalidate_by_explicit_keys(self) -> None:
        cache = self.make_cache()
        cache.put("a", _cached("alimentos"), normalization=_NORM)
        cache.put("b", _cached("bebidas"), normalization=_NORM)
        cache.put("c", _cached("carnes"), normalization=_NORM)

        removed = cache.invalidate(CacheFilter(keys=("a", "c")))

        assert removed == 2
        assert cache.lookup("a", normalization=_NORM) is None
        assert cache.lookup("b", normalization=_NORM) is not None
        assert cache.lookup("c", normalization=_NORM) is None

    def test_an_entry_is_invisible_under_another_normalization(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization="norm-a")

        assert cache.lookup("aceite", normalization="norm-b") is None
        assert cache.lookup("aceite", normalization="norm-a").category == "alimentos"

    def test_one_description_holds_one_entry_per_normalization(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization="norm-a")
        cache.put("aceite", _cached("bebidas"), normalization="norm-b")
        cache.put("aceite", _cached("carnes"), normalization="norm-b")

        assert cache.lookup("aceite", normalization="norm-a").category == "alimentos"
        assert cache.lookup("aceite", normalization="norm-b").category == "carnes"

    def test_invalidate_all_removes_every_normalization(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization="norm-a")
        cache.put("aceite", _cached("bebidas"), normalization="norm-b")

        assert cache.invalidate() == 2
        assert cache.lookup("aceite", normalization="norm-a") is None
        assert cache.lookup("aceite", normalization="norm-b") is None

    def test_invalidate_by_key_removes_it_under_every_normalization(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization="norm-a")
        cache.put("aceite", _cached("bebidas"), normalization="norm-b")
        cache.put("arroz", _cached("alimentos"), normalization="norm-a")

        assert cache.invalidate(CacheFilter(keys=("aceite",))) == 2
        assert cache.lookup("arroz", normalization="norm-a") is not None

    def test_a_filter_summarizes_itself_for_the_audit_record(self) -> None:
        summary = CacheFilter(source_tier="tier1", taxonomy_version="v1").summary()

        assert "tier1" in summary and "v1" in summary
        assert CacheFilter().summary() == "all entries"

    def test_lookup_many_answers_each_hit_and_leaves_out_each_miss(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos", keys=("actividad",)), normalization=_NORM)
        cache.put("arroz", _cached("cereales"), normalization=_NORM)
        cache.put("leche", _cached("lacteos"), normalization="norm-b")

        found = cache.lookup_many(["aceite", "arroz", "leche", "nunca visto"], normalization=_NORM)

        assert set(found) == {"aceite", "arroz"}
        assert found["aceite"] == cache.lookup("aceite", normalization=_NORM)
        assert found["aceite"].context_keys == ("actividad",)
        assert found["arroz"].category == "cereales"

    def test_lookup_many_of_a_repeated_or_absent_description_is_safe(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization=_NORM)

        assert set(cache.lookup_many(["aceite", "aceite"], normalization=_NORM)) == {"aceite"}
        assert cache.lookup_many([], normalization=_NORM) == {}
        assert cache.lookup_many(["nunca visto"], normalization=_NORM) == {}

    def test_put_many_stores_each_entry_as_put_does(self) -> None:
        one_by_one, batched = self.make_cache(), self.make_cache()
        at = datetime(2026, 1, 1, tzinfo=UTC)
        entries = [
            ("aceite", _cached("alimentos", keys=("actividad", "sector"), cached_at=at)),
            (
                "arroz",
                _cached("cereales", source_tier="tier3", taxonomy_version="v2", cached_at=at),
            ),
            ("sin fecha", _cached("otros", cached_at=at)),
        ]
        for key, entry in entries:
            one_by_one.put(key, entry, normalization=_NORM)

        batched.put_many(entries, normalization=_NORM)

        for key, _ in entries:
            assert batched.lookup(key, normalization=_NORM) == one_by_one.lookup(
                key, normalization=_NORM
            )

    def test_put_many_lets_the_later_of_two_entries_for_a_description_win(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("viejo"), normalization=_NORM)

        cache.put_many(
            [("aceite", _cached("alimentos")), ("aceite", _cached("bebidas"))], normalization=_NORM
        )

        assert cache.lookup("aceite", normalization=_NORM).category == "bebidas"

    def test_put_many_leaves_another_normalization_untouched(self) -> None:
        cache = self.make_cache()
        cache.put("aceite", _cached("alimentos"), normalization="norm-b")

        cache.put_many([("aceite", _cached("bebidas"))], normalization=_NORM)
        cache.put_many([], normalization=_NORM)

        assert cache.lookup("aceite", normalization="norm-b").category == "alimentos"
        assert cache.lookup("aceite", normalization=_NORM).category == "bebidas"

    def test_put_many_stamps_an_entry_with_no_timestamp_as_put_does(self) -> None:
        cache = self.make_cache()

        cache.put_many([("aceite", _cached("alimentos", cached_at=None))], normalization=_NORM)
        cache.put("arroz", _cached("cereales", cached_at=None), normalization=_NORM)

        assert (cache.lookup("aceite", normalization=_NORM).cached_at is None) == (
            cache.lookup("arroz", normalization=_NORM).cached_at is None
        )
