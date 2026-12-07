from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from einvoice.adapters.memory import (
    InMemoryAuditLog,
    InMemoryCommandLog,
    InMemoryItemStore,
    InMemoryLockService,
    InMemoryMetricsStore,
    InMemoryOutputSink,
    InMemoryRetentionLog,
)
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.cache import CachedResult, InMemoryCache
from einvoice.cascade import build_item_classifier
from einvoice.classifiers import StubClassifier
from einvoice.conformance.contracts import _later, _result
from einvoice.jobs import (
    TAXONOMY_LOCK,
    ExportDrain,
    ExportReport,
    InvalidationReport,
    PurgeChunkBoundExceeded,
    classify_once,
    export_once,
    harvest_reviews_once,
    invalidate_cache_once,
    purge_once,
    run_janitor,
    snapshot_backlog,
)
from einvoice.jobs._record import record_chunk
from einvoice.normalize import DEFAULT_NORMALIZATION as _DEFAULT_NORMALIZATION
from einvoice.normalize import behaviour_fingerprint as _behaviour_fingerprint
from einvoice.ports import CacheFilter, StoreUnavailable
from einvoice.retention import TARGETS, RetentionPolicy
from einvoice.sinks import FileOutputSink, MultiSink
from einvoice.tiers import default_tiers
from einvoice.types import (
    ABSTAINED,
    ClassificationResult,
    Item,
    ItemState,
    UnexportedBatch,
    WriteReceipt,
)
from taxonomy.schema import Category, Taxonomy
from thresholds.schema import Band, ThresholdPolicy

_NORM = _behaviour_fingerprint(_DEFAULT_NORMALIZATION)

_POLICY = ThresholdPolicy(
    version="v1",
    currency="XTS",
    unknown_value_band="high",
    bands=[Band("high", Decimal("0"), None, 0.90, 0.85, 0.80)],
)


def _items(n):
    return [Item(invoice_id=f"INV-{i}", line_no=1, description="aceite de oliva") for i in range(n)]


def _memory_pipeline():
    store = InMemoryItemStore()
    audit = InMemoryAuditLog()
    return store, InMemoryCache(), audit, InMemoryMetricsStore(store, audit)


def _stub(name):
    return StubClassifier(
        name=name,
        version=f"stub-{name}-1",
        taxonomy_version="v1",
        categories=["aceites", "cementos"],
        confidence_range=(0.0, 0.5),
        seed=0,
    )


def _deferring_classifier(cache):
    return build_item_classifier(
        cache=cache,
        policy=_POLICY,
        taxonomy_version="v1",
        tiers=default_tiers(_stub("tier1"), _stub("tier2")),
    )


def _finished(item):
    return ClassificationResult(
        item=item,
        state=ItemState.DONE,
        final_category="aceites",
        final_confidence=0.97,
        final_source="tier1",
        taxonomy_version="v1",
    )


def test_a_classify_run_records_what_it_did_and_what_it_left():
    store, cache, audit, metrics = _memory_pipeline()
    store.insert_items(_items(3))

    report = classify_once(
        store,
        cache,
        _deferring_classifier(cache),
        limit=3,
        audit=audit,
        metrics=metrics,
        remaining_state=ItemState.AWAITING_TIER3,
    )

    entry = list(audit.entries("classify_run"))[-1]
    assert entry["processed"] == 3
    assert entry["by_state"] == {"AWAITING_TIER3": 3}
    assert entry["remaining"] == report.remaining == 3
    assert entry["cache"] == {
        "lookups": 3,
        "hits": 0,
        "admitted": 0,
        "rejected_weak": 0,
        "rejected_context": 0,
    }


def test_a_second_chunk_reports_its_own_cache_figures_rather_than_the_running_total():
    store, cache, audit, metrics = _memory_pipeline()
    store.insert_items(_items(6))
    classifier = _deferring_classifier(cache)

    first = classify_once(
        store,
        cache,
        classifier,
        limit=3,
        audit=audit,
        metrics=metrics,
        remaining_state=ItemState.AWAITING_TIER3,
    )
    second = classify_once(
        store,
        cache,
        classifier,
        limit=3,
        audit=audit,
        metrics=metrics,
        remaining_state=ItemState.AWAITING_TIER3,
    )

    assert first.cache["lookups"] == 3
    assert second.cache["lookups"] == 3, "the second chunk reported a running total"
    assert list(audit.entries("classify_run"))[-1]["cache"]["lookups"] == 3


def test_the_remainder_counts_only_the_state_the_backlog_lives_in():
    store, cache, audit, metrics = _memory_pipeline()
    items = _items(3)
    store.insert_items(items)
    store.record_result(_finished(items[0]))

    report = classify_once(
        store,
        cache,
        _deferring_classifier(cache),
        limit=10,
        audit=audit,
        metrics=metrics,
        remaining_state=ItemState.AWAITING_TIER3,
    )

    assert report.processed == 2
    assert report.remaining == 2, "the finished item is not part of the backlog"
    assert list(audit.entries("classify_run"))[-1]["remaining"] == 2


def test_a_run_that_was_given_no_metrics_reports_no_remainder():
    store, cache, audit, _ = _memory_pipeline()
    store.insert_items(_items(1))

    report = classify_once(store, cache, _deferring_classifier(cache), limit=1, audit=audit)

    assert report.remaining is None
    assert list(audit.entries("classify_run"))[-1]["remaining"] is None


def test_a_failed_audit_write_does_not_cost_the_run_its_outcome(capsys):
    store, cache, _, _ = _memory_pipeline()
    store.insert_items(_items(1))

    class _Broken:
        def record(self, kind, payload):
            raise RuntimeError("audit database unreachable")

    report = classify_once(store, cache, _deferring_classifier(cache), limit=1, audit=_Broken())

    assert report.processed == 1
    assert "audit database unreachable" in capsys.readouterr().err, (
        "a swallowed audit failure must still announce itself"
    )


def test_a_backlog_snapshot_records_the_items_awaiting_tier3():
    store, cache, audit, metrics = _memory_pipeline()
    items = _items(3)
    store.insert_items(items)
    store.record_result(_finished(items[0]))
    classify_once(store, cache, _deferring_classifier(cache), limit=3)

    assert snapshot_backlog(metrics, audit) == 2

    entry = list(audit.entries("backlog_snapshot"))[-1]
    assert entry["awaiting_tier3"] == 2, "the finished item is not part of the backlog"


def test_a_failed_snapshot_write_is_announced_rather_than_raised(capsys):
    _, _, _, metrics = _memory_pipeline()

    class _Unreachable:
        def record(self, kind, payload):
            raise RuntimeError("audit database unreachable")

    assert snapshot_backlog(metrics, _Unreachable()) == 0
    assert "audit database unreachable" in capsys.readouterr().err


def test_a_failed_audit_write_does_not_cost_the_janitor_its_work(capsys):
    store, _, _, _ = _memory_pipeline()
    real = InMemoryAuditLog()

    class _BrokenOnRun:
        def record(self, kind, payload):
            if kind == "janitor_run":
                raise RuntimeError("audit database unreachable")
            real.record(kind, payload)

        def entries(self, kind=None):
            return real.entries(kind)

    store.insert_items(_items(1))
    store.claim_pending(1)

    report = run_janitor(
        store,
        _BrokenOnRun(),
        tier12_after=timedelta(seconds=-1),
        tier3_after=timedelta(hours=6),
        max_retries=3,
    )

    assert report.requeued == 1, "the recovery succeeded and must be reported as such"
    assert "audit database unreachable" in capsys.readouterr().err


def test_the_janitor_leaves_the_backlog_snapshot_to_its_own_chore():
    store, cache, audit, _ = _memory_pipeline()
    store.insert_items(_items(2))
    classify_once(store, cache, _deferring_classifier(cache), limit=2)

    report = run_janitor(
        store,
        audit,
        tier12_after=timedelta(hours=1),
        tier3_after=timedelta(hours=6),
        max_retries=3,
    )

    assert report.requeued == 0
    assert list(audit.entries("backlog_snapshot")) == []
    assert list(audit.entries("janitor_run")), "the janitor still records its own run"


def _cached(category="aceites", source_tier="tier1"):
    return CachedResult(
        category=category,
        confidence=0.9,
        source_tier=source_tier,
        model_versions={source_tier: "stub-1"},
        taxonomy_version="v1",
    )


class _LockSpy:
    def __init__(self, real):
        self._real = real
        self.calls: list[tuple[str, str]] = []

    @property
    def capabilities(self):
        return self._real.capabilities

    def acquire_exclusive(self, name, *, timeout=None):
        self.calls.append((name, "exclusive"))
        return self._real.acquire_exclusive(name, timeout=timeout)

    def acquire_shared(self, name, *, timeout=None):
        self.calls.append((name, "shared"))
        return self._real.acquire_shared(name, timeout=timeout)


def test_an_invalidation_records_what_it_removed():
    cache = InMemoryCache()
    cache.put("aceite de oliva", _cached(), normalization=_NORM)
    cache.put("cemento gris", _cached(category="cementos"), normalization=_NORM)
    audit = InMemoryAuditLog()

    report = invalidate_cache_once(
        cache,
        InMemoryLockService(),
        audit,
        filter=CacheFilter(),
        actor="ana",
        reason="stale after a data fix",
    )

    assert report == InvalidationReport(removed=2, filter_summary="all entries")
    assert len(cache) == 0
    (entry,) = list(audit.entries("cache_invalidation"))
    assert entry["actor"] == "ana"
    assert entry["reason"] == "stale after a data fix"
    assert entry["rows_removed"] == 2
    assert entry["filter_summary"] == "all entries"


def test_an_invalidation_holds_the_taxonomy_lock_exclusively():
    cache, audit = InMemoryCache(), InMemoryAuditLog()
    cache.put("aceite de oliva", _cached(), normalization=_NORM)
    spy = _LockSpy(InMemoryLockService())

    invalidate_cache_once(
        cache,
        spy,
        audit,
        filter=CacheFilter(),
        actor="ana",
        reason="cleanup",
    )

    assert spy.calls == [(TAXONOMY_LOCK, "exclusive")]


def test_a_failed_audit_write_does_not_cost_the_invalidation_its_work(capsys):
    cache = InMemoryCache()
    cache.put("aceite de oliva", _cached(), normalization=_NORM)

    class _BrokenAudit:
        def record(self, kind, payload):
            raise RuntimeError("audit database unreachable")

        def entries(self, kind=None):
            return iter(())

    report = invalidate_cache_once(
        cache,
        InMemoryLockService(),
        _BrokenAudit(),
        filter=CacheFilter(),
        actor="ana",
        reason="cleanup",
    )

    assert report.removed == 1
    assert len(cache) == 0
    assert "audit database unreachable" in capsys.readouterr().err


def _store_with_two_finished_items() -> InMemoryItemStore:
    store = InMemoryItemStore()
    store.insert_items(_items(2))
    for item in store.claim_pending(2):
        store.record_result(_finished(item))
    return store


def test_export_marks_only_after_the_sink_returns():
    store = _store_with_two_finished_items()

    class Exploding:
        def write(self, results):
            raise RuntimeError("sink is down")

        def supports_partial_results(self):
            return True

    with pytest.raises(RuntimeError):
        export_once(store, Exploding(), limit=10)
    assert len(store.unexported(10).results) == 2


def test_export_is_idempotent_across_runs():
    store, sink = _store_with_two_finished_items(), InMemoryOutputSink()
    export_once(store, sink, limit=10)
    second = export_once(store, sink, limit=10)
    assert second.offered == 0
    assert len(sink.rows) == 2


def test_export_refuses_a_sink_that_replaces_its_contents(tmp_path):
    store = _store_with_two_finished_items()
    with pytest.raises(ValueError) as refusal:
        export_once(store, FileOutputSink(str(tmp_path / "out.csv")), limit=1)
    assert "supports_partial_results" in str(refusal.value)


def test_export_audits_what_it_delivered():
    store, sink, audit = _store_with_two_finished_items(), InMemoryOutputSink(), InMemoryAuditLog()
    export_once(store, sink, limit=10, audit=audit)
    [entry] = list(audit.entries("export_run"))
    assert entry["written"] == 2
    assert entry["sink"] == "memory"


def test_a_no_op_export_still_records_a_run():
    store, audit = InMemoryItemStore(), InMemoryAuditLog()

    report = export_once(store, InMemoryOutputSink(), limit=10, audit=audit)

    assert report == ExportReport(offered=0, written=0, marked=0, sink="")
    [entry] = list(audit.entries("export_run"))
    assert entry["offered"] == 0
    assert entry["written"] == 0
    assert entry["marked"] == 0
    assert entry["sink"] == ""
    assert entry["parts"] == {}


class _NamedSink:
    def __init__(self, name):
        self._name = name
        self.rows: list = []

    def write(self, results):
        results = list(results)
        self.rows.extend(results)
        return WriteReceipt(written=len(results), sink=self._name)

    def supports_partial_results(self):
        return True


def test_export_audits_the_fan_out_breakdown():
    store, audit = _store_with_two_finished_items(), InMemoryAuditLog()
    sink = MultiSink((_NamedSink("alpha"), _NamedSink("beta")))

    export_once(store, sink, limit=10, audit=audit)

    [entry] = list(audit.entries("export_run"))
    assert entry["parts"] == {"alpha": 2, "beta": 2}


def _harvest_taxonomy(version="v1") -> Taxonomy:
    return Taxonomy(
        version=version,
        categories=[
            Category(id="alimentos", name="Alimentos", description="food"),
            Category(id="bebidas", name="Bebidas", description="drink"),
        ],
    )


def _store_with_a_review(category: str) -> InMemoryItemStore:
    store = InMemoryItemStore()
    store.insert_items(_items(1))
    [item] = store.claim_pending(1)
    store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE, category="alimentos"))
    store.record_review(
        item.invoice_id, item.line_no, category=category, by="a@example.org", at=_later()
    )
    return store


def test_harvest_records_a_valid_review():
    store = _store_with_a_review("bebidas")
    report = harvest_reviews_once(store, _harvest_taxonomy(), limit=10)
    assert (report.offered, report.recorded, report.rejected) == (1, 1, 0)


def test_harvest_skips_a_category_outside_the_taxonomy_and_says_so():
    store = _store_with_a_review("not-a-real-category")
    report = harvest_reviews_once(store, _harvest_taxonomy(), limit=10)
    assert (report.offered, report.recorded, report.rejected) == (1, 0, 1)
    assert store.example_count() == 0


def test_harvest_never_records_the_reserved_abstention_as_an_example():
    store = _store_with_a_review(ABSTAINED)
    careless = Taxonomy(
        version="v1",
        categories=[
            *_harvest_taxonomy().categories,
            Category(id=ABSTAINED, name="Abstencion", description="reserved"),
        ],
    )

    report = harvest_reviews_once(store, careless, limit=10)

    assert (report.recorded, report.rejected) == (0, 1)
    assert store.example_count() == 0


def test_harvest_leaves_a_rejected_review_pending():
    store = _store_with_a_review("not-a-real-category")
    harvest_reviews_once(store, _harvest_taxonomy(), limit=10)
    assert len(store.pending_reviews(10)) == 1


def test_harvest_is_never_offered_an_out_of_scope_review():
    store = InMemoryItemStore()
    store.insert_items(_items(1))
    [item] = store.claim_pending(1)
    store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE, category="alimentos"))
    store.record_review(
        item.invoice_id,
        item.line_no,
        out_of_scope_reason="not_goods_or_services",
        by="a@example.org",
        at=_later(),
    )

    report = harvest_reviews_once(store, _harvest_taxonomy(), limit=10)

    assert (report.offered, report.recorded, report.rejected) == (0, 0, 0)
    assert store.has_pending_reviews() is False


def test_harvest_audits_a_rejection():
    store = _store_with_a_review("not-a-real-category")
    audit = InMemoryAuditLog()
    harvest_reviews_once(store, _harvest_taxonomy(), limit=10, audit=audit)
    [entry] = list(audit.entries("review_harvest"))
    assert entry["rejected"] == 1


def test_harvest_records_the_active_taxonomy_version_not_the_items_own():
    store = _store_with_a_review("bebidas")
    harvest_reviews_once(store, _harvest_taxonomy("v2"), limit=10)
    assert store.example_taxonomy_versions() == ["v2"]


def _policy(windows: dict) -> RetentionPolicy:
    return RetentionPolicy(windows=windows)


def _purge_pipeline():
    return InMemoryItemStore(), InMemoryAuditLog(), InMemoryCommandLog(), InMemoryRetentionLog()


def _done_and_exported(n: int) -> InMemoryItemStore:
    store = InMemoryItemStore()
    items = _items(n)
    store.insert_items(items)
    for item in store.claim_pending(n):
        store.record_result(_result(item, state=ItemState.DONE))
    store.mark_exported([(item.invoice_id, item.line_no) for item in items], at=_later())
    return store


_ALREADY_DUE = timedelta(seconds=-1)


def test_a_target_with_nothing_to_delete_still_records_a_pass():
    store, audit, commands, retention_log = _purge_pipeline()
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    report = purge_once(
        store,
        audit,
        commands,
        retention_log,
        policy=policy,
        targets=["invoice_items:DONE"],
    )

    [target_report] = report.targets
    assert (target_report.target, target_report.deleted, target_report.chunks) == (
        "invoice_items:DONE",
        0,
        1,
    )
    [record] = list(retention_log.records())
    assert (record["target"], record["deleted"]) == ("invoice_items:DONE", 0)


def test_the_chunk_loop_terminates_and_reports_how_many_chunks_it_took():
    store = _done_and_exported(5)
    audit, commands, retention_log = (
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    report = purge_once(
        store,
        audit,
        commands,
        retention_log,
        policy=policy,
        targets=["invoice_items:DONE"],
        chunk=2,
    )

    [target_report] = report.targets
    assert (target_report.deleted, target_report.chunks) == (5, 3)
    assert report.deleted == 5
    assert len(store) == 0


def test_only_the_named_targets_are_purged():
    store = InMemoryItemStore()
    done_item = Item(invoice_id="INV-done", line_no=1, description="aceite de oliva")
    failed_item = Item(invoice_id="INV-failed", line_no=1, description="aceite de oliva")
    store.insert_items([done_item, failed_item])
    for item in store.claim_pending(2):
        state = ItemState.DONE if item.invoice_id == "INV-done" else ItemState.FAILED
        store.record_result(_result(item, state=state))
    store.mark_exported([("INV-done", 1), ("INV-failed", 1)], at=_later())
    audit, commands, retention_log = (
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy(
        {
            "invoice_items:DONE": _ALREADY_DUE,
            "invoice_items:FAILED": _ALREADY_DUE,
        }
    )

    purge_once(
        store,
        audit,
        commands,
        retention_log,
        policy=policy,
        targets=["invoice_items:DONE"],
    )

    assert store.get_result("INV-done", 1) is None
    assert store.get_result("INV-failed", 1) is not None


def test_an_unknown_target_is_refused_before_anything_is_deleted():
    store = _done_and_exported(1)
    audit, commands, retention_log = (
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    with pytest.raises(ValueError, match="not-a-target"):
        purge_once(
            store,
            audit,
            commands,
            retention_log,
            policy=policy,
            targets=["invoice_items:DONE", "not-a-target"],
        )

    assert len(store) == 1
    assert list(retention_log.records()) == []


def test_a_dry_run_writes_no_purge_record():
    store = _done_and_exported(3)
    audit, commands, retention_log = (
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    report = purge_once(
        store,
        audit,
        commands,
        retention_log,
        policy=policy,
        targets=["invoice_items:DONE"],
        dry_run=True,
    )

    assert report.targets[0].deleted == 3, "a dry run reports what it would delete"
    assert len(store) == 3, "a dry run must change nothing"
    assert list(retention_log.records()) == []


def test_a_failed_retention_write_costs_the_run_its_exit_status(capsys):
    store = _done_and_exported(2)
    audit, commands = InMemoryAuditLog(), InMemoryCommandLog()
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    class _BrokenRetentionLog:
        def record(self, entries):
            raise RuntimeError("retention log unreachable")

    report = purge_once(
        store,
        audit,
        commands,
        _BrokenRetentionLog(),
        policy=policy,
        targets=["invoice_items:DONE"],
    )

    assert report.recorded is False
    assert report.deleted == 2, "the delete already happened and cannot be undone"
    assert "retention log unreachable" in capsys.readouterr().err


def test_the_postgres_only_targets_are_absent_rather_than_zero_when_no_tables_adapter_is_given():
    store, audit, commands, retention_log = _purge_pipeline()
    portable = [t for t in TARGETS if t not in ("invoice_landing", "classified_items_output")]
    policy = _policy(dict.fromkeys(portable, _ALREADY_DUE))

    report = purge_once(store, audit, commands, retention_log, policy=policy)

    seen = {t.target for t in report.targets}
    assert "invoice_landing" not in seen
    assert "classified_items_output" not in seen
    assert seen == set(portable)
    assert {r["target"] for r in retention_log.records()} == seen


def test_every_cutoff_derives_from_one_instant():
    store = InMemoryItemStore()
    [item] = _items(1)
    store.insert_items([item])
    for claimed in store.claim_pending(1):
        store.record_result(_result(claimed, state=ItemState.DONE))
    audit, commands, retention_log = (
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy(
        {
            "invoice_items:DONE": timedelta(days=1),
            "audit_entries": timedelta(days=2),
        }
    )

    calls = []

    def counting_now():
        calls.append(datetime.now(UTC))
        return calls[-1]

    report = purge_once(
        store,
        audit,
        commands,
        retention_log,
        policy=policy,
        targets=["invoice_items:DONE", "audit_entries"],
        now=counting_now,
    )

    assert len(calls) == 1, "every target's cutoff must derive from the same instant"
    instant = calls[0]
    by_target = {t.target: t.cutoff for t in report.targets}
    assert by_target["invoice_items:DONE"] == instant - timedelta(days=1)
    assert by_target["audit_entries"] == instant - timedelta(days=2)


class _NeverDrains:
    def purge(self, before, *, limit=None, dry_run=False):
        return limit


def test_a_target_that_never_drains_raises_rather_than_reporting_completion(monkeypatch):
    monkeypatch.setattr("einvoice.jobs.purge.MAX_PURGE_CHUNKS", 3)
    store, commands, retention_log = (
        InMemoryItemStore(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
    )
    policy = _policy({"audit_entries": _ALREADY_DUE})

    with pytest.raises(PurgeChunkBoundExceeded, match="audit_entries"):
        purge_once(
            store,
            _NeverDrains(),
            commands,
            retention_log,
            policy=policy,
            targets=["audit_entries"],
            chunk=2,
        )

    assert list(retention_log.records()) == [], "a target that never drained must write no row"


def test_earlier_completed_targets_survive_when_a_later_target_never_drains(monkeypatch):
    monkeypatch.setattr("einvoice.jobs.purge.MAX_PURGE_CHUNKS", 3)
    store = _done_and_exported(1)
    commands, retention_log = InMemoryCommandLog(), InMemoryRetentionLog()
    policy = _policy(
        {
            "invoice_items:DONE": _ALREADY_DUE,
            "audit_entries": _ALREADY_DUE,
        }
    )

    with pytest.raises(PurgeChunkBoundExceeded):
        purge_once(
            store,
            _NeverDrains(),
            commands,
            retention_log,
            policy=policy,
            targets=["invoice_items:DONE", "audit_entries"],
            chunk=2,
        )

    [record] = list(retention_log.records())
    assert record["target"] == "invoice_items:DONE"


def test_a_dry_run_reports_the_same_chunk_count_a_real_run_would_take():
    dry_store = _done_and_exported(25)
    real_store = _done_and_exported(25)
    policy = _policy({"invoice_items:DONE": _ALREADY_DUE})

    dry_report = purge_once(
        dry_store,
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
        policy=policy,
        targets=["invoice_items:DONE"],
        chunk=10,
        dry_run=True,
    )
    real_report = purge_once(
        real_store,
        InMemoryAuditLog(),
        InMemoryCommandLog(),
        InMemoryRetentionLog(),
        policy=policy,
        targets=["invoice_items:DONE"],
        chunk=10,
    )

    assert dry_report.targets[0].chunks == real_report.targets[0].chunks
    assert dry_report.targets[0].deleted == real_report.targets[0].deleted == 25


def test_export_once_returns_the_cursor_of_its_last_new_item():
    store = _store_with_two_finished_items()
    expected = store.unexported(10).cursor

    report = export_once(store, InMemoryOutputSink(), limit=10)

    assert report.cursor is not None
    assert report.cursor == expected


class _RecordingStore:
    def __init__(self, inner):
        self.inner = inner
        self.afters = []

    def unexported(self, limit, *, after=None):
        self.afters.append(after)
        return self.inner.unexported(limit, after=after)

    def mark_exported(self, keys, *, at, offered=None):
        return self.inner.mark_exported(keys, at=at, offered=offered)


def test_the_worker_output_job_resets_its_cursor_on_a_short_batch():
    inner = InMemoryItemStore()
    inner.insert_items(_items(5))
    for item in inner.claim_pending(5):
        inner.record_result(_finished(item))
    store, sink, drain = _RecordingStore(inner), InMemoryOutputSink(), ExportDrain()

    offered = [drain.run(store, sink, limit=2).offered for _ in range(5)]

    assert offered == [2, 2, 1, 0, 0]
    assert store.afters[0] is None
    assert store.afters[1] is not None
    assert store.afters[2] is not None
    assert store.afters[3] is None
    assert store.afters[4] is None


def test_a_drain_exports_an_item_that_became_owed_behind_its_cursor_in_one_run():
    clock = {"now": datetime(2026, 1, 1, 12, 0, tzinfo=UTC)}
    inner = InMemoryItemStore(now=lambda: clock["now"])
    inner.insert_items(_items(3))
    first, second, late = inner.claim_pending(3)
    for offset, item in ((10, first), (11, second)):
        clock["now"] = datetime(2026, 1, 1, 12, 0, offset, tzinfo=UTC)
        inner.record_result(_finished(item))
    sink, drain = InMemoryOutputSink(), ExportDrain()
    assert drain.run(inner, sink, limit=2).offered == 2
    assert drain.cursor is not None

    clock["now"] = datetime(2026, 1, 1, 12, 0, 5, tzinfo=UTC)
    inner.record_result(_finished(late))
    report = drain.run(inner, sink, limit=2)

    assert report.offered == 1
    assert report.marked == 1
    assert drain.cursor is None
    assert len(sink.rows) == 3


class _ScriptedStore:
    def __init__(self, batches):
        self.batches = list(batches)
        self.afters = []

    def unexported(self, limit, *, after=None):
        self.afters.append(after)
        return self.batches.pop(0)

    def mark_exported(self, keys, *, at, offered=None):
        return len(keys)


def test_a_full_batch_of_only_review_rows_keeps_the_previous_cursor():
    results = [_finished(item) for item in _items(2)]
    cursor = (datetime(2026, 1, 1, tzinfo=UTC), "a")
    store = _ScriptedStore(
        [
            UnexportedBatch(results, cursor),
            UnexportedBatch(results, None),
            UnexportedBatch([], None),
        ]
    )
    drain = ExportDrain()

    drain.run(store, InMemoryOutputSink(), limit=2)
    drain.run(store, InMemoryOutputSink(), limit=2)

    assert drain.cursor == cursor
    assert store.afters == [None, cursor]


def test_a_chunk_is_not_retried_row_by_row_against_a_store_that_cannot_be_reached(
    unreachable_pool,
):
    store = PostgresItemStore(unreachable_pool)
    single_writes = []
    store.record_result = single_writes.append

    with pytest.raises(StoreUnavailable):
        record_chunk(store, [_finished(item) for item in _items(5)])

    assert single_writes == []


def test_a_chunk_refused_over_one_row_is_still_retried_row_by_row():
    store = InMemoryItemStore()
    items = _items(3)
    store.insert_items(items)

    record_many = store.record_results

    def refuse(results):
        raise ValueError("the store refused one row")

    def refuse_the_second(result):
        if result.item.invoice_id == "INV-1":
            raise ValueError("the store refused this row")
        record_many([result])

    store.record_results = refuse
    store.record_result = refuse_the_second

    written, failure = record_chunk(store, [_finished(item) for item in items])

    assert [r.item.invoice_id for r in written] == ["INV-0", "INV-2"]
    assert str(failure) == "the store refused this row"
