from __future__ import annotations

from typing import Any

import pytest

from einvoice.conformance._fixtures import _policy
from einvoice.ports import InvalidPolicy, InvalidTaxonomy, UnknownVersion, VersionExists
from taxonomy.schema import Category, Taxonomy


def _taxonomy(
    version: str = "v1", category: str = "alimentos", *, duplicate: bool = False
) -> Taxonomy:
    categories = [Category(id=category, name=category, description=category)]
    if duplicate:
        categories.append(Category(id=category, name="otro", description="otro"))
    return Taxonomy(version=version, categories=categories)


class ReferenceStoreContract:
    def make_store(self) -> Any:
        raise NotImplementedError

    def test_loading_does_not_promote(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))

        assert store.current_threshold_policy() is None

    def test_promotion_makes_a_version_current(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))
        store.promote_threshold_policy("v1")

        assert store.current_threshold_policy().version == "v1"

    def test_exactly_one_version_is_current(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))
        store.load_threshold_policy(_policy("v2"))
        store.promote_threshold_policy("v1")
        store.promote_threshold_policy("v2")

        assert store.current_threshold_policy().version == "v2"

    def test_promoting_an_unknown_policy_version_raises(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))
        store.promote_threshold_policy("v1")

        with pytest.raises(UnknownVersion):
            store.promote_threshold_policy("nope")

        assert store.current_threshold_policy().version == "v1"

    def test_promoting_an_unknown_taxonomy_version_raises(self) -> None:
        store = self.make_store()

        with pytest.raises(UnknownVersion):
            store.promote_taxonomy("nope")

        assert store.current_taxonomy() is None

    def test_reloading_an_existing_policy_version_is_refused(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))

        with pytest.raises(VersionExists):
            store.load_threshold_policy(_policy("v1"))

    def test_reloading_an_existing_taxonomy_version_is_refused(self) -> None:
        store = self.make_store()
        store.load_taxonomy(_taxonomy("v1"))

        with pytest.raises(VersionExists):
            store.load_taxonomy(_taxonomy("v1", category="otro"))

        store.promote_taxonomy("v1")
        assert [c.id for c in store.current_taxonomy().categories] == ["alimentos"]

    def test_a_taxonomy_with_duplicate_category_ids_is_refused_on_load(self) -> None:
        store = self.make_store()

        with pytest.raises(InvalidTaxonomy) as raised:
            store.load_taxonomy(_taxonomy("bad", duplicate=True))

        assert raised.value.errors
        assert store.current_taxonomy() is None
        with pytest.raises(UnknownVersion):
            store.promote_taxonomy("bad")
        assert not any(entry.get("version") == "bad" for entry in store.changes())

    def test_an_invalid_policy_is_refused_on_load(self) -> None:
        store = self.make_store()

        with pytest.raises(InvalidPolicy) as raised:
            store.load_threshold_policy(_policy("bad", valid=False))

        assert raised.value.errors

    def test_a_refused_load_leaves_no_trace(self) -> None:
        store = self.make_store()

        with pytest.raises(InvalidPolicy):
            store.load_threshold_policy(_policy("bad", valid=False))

        with pytest.raises(UnknownVersion):
            store.promote_threshold_policy("bad")
        assert not any(entry.get("version") == "bad" for entry in store.changes())

    def test_promotion_is_audited(self) -> None:
        store = self.make_store()
        store.load_threshold_policy(_policy("v1"))
        store.promote_threshold_policy("v1", actor="alice")

        assert any("alice" in str(entry) for entry in store.changes())
