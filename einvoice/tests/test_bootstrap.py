from einvoice.adapters.memory import InMemoryReferenceStore
from einvoice.bootstrap import ensure_reference_data
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
POLICY = load_policy("profiles/example/thresholds/v1.yaml")


def test_a_fresh_store_gets_both_promoted():
    store = InMemoryReferenceStore()

    report = ensure_reference_data(store, taxonomy=TAXONOMY, policy=POLICY, actor="worker")

    assert report.taxonomy_version == TAXONOMY.version
    assert report.policy_version == POLICY.version
    assert store.current_taxonomy().version == TAXONOMY.version
    assert store.current_threshold_policy().version == POLICY.version


def test_a_current_version_is_left_alone_even_when_the_file_is_newer():
    store = InMemoryReferenceStore()
    store.load_taxonomy(TAXONOMY, actor="ana")
    store.promote_taxonomy(TAXONOMY.version, actor="ana")
    store.load_threshold_policy(POLICY, actor="ana")
    store.promote_threshold_policy(POLICY.version, actor="ana")
    newer_taxonomy = TAXONOMY.__class__(version="v2", categories=TAXONOMY.categories)

    report = ensure_reference_data(store, taxonomy=newer_taxonomy, policy=POLICY, actor="worker")

    assert report.taxonomy_version is None
    assert report.policy_version is None
    assert store.current_taxonomy().version == TAXONOMY.version


def test_a_loaded_but_unpromoted_version_is_promoted_without_a_reload():
    store = InMemoryReferenceStore()
    store.load_taxonomy(TAXONOMY, actor="ana")

    report = ensure_reference_data(store, taxonomy=TAXONOMY, policy=POLICY, actor="worker")

    assert report.taxonomy_version == TAXONOMY.version
    assert store.current_taxonomy().version == TAXONOMY.version


def test_the_promotion_is_attributed_to_the_actor():
    store = InMemoryReferenceStore()
    ensure_reference_data(store, taxonomy=TAXONOMY, policy=POLICY, actor="worker")

    actors = {change["actor"] for change in store.changes()}
    assert actors == {"worker"}
