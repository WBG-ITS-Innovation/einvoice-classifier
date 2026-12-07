from dataclasses import replace
from datetime import UTC, datetime
from typing import ClassVar

import pytest

from einvoice import ports
from einvoice.adapters.memory import (
    InMemoryAuditLog,
    InMemoryCommandLog,
    InMemoryItemStore,
    InMemoryLockService,
    InMemoryMetricsStore,
    InMemoryOutputSink,
    InMemoryReferenceStore,
    InMemoryRetentionLog,
    InMemorySpendStore,
    InMemoryWaker,
)
from einvoice.adapters.memory.items import _key
from einvoice.conformance import (
    AuditLogContract,
    CommandLogContract,
    ItemStoreContract,
    LockServiceContract,
    MetricsStoreContract,
    OutputSinkContract,
    ReferenceStoreContract,
    RetentionLogContract,
    SpendStoreContract,
    WakerContract,
)
from einvoice.conformance.contracts import _items, _result
from einvoice.metrics import TierEscalation
from einvoice.types import (
    TERMINAL_STATES,
    ItemState,
    PurgeOutcome,
    Review,
    UnexportedBatch,
    WriteReceipt,
)


class TestInMemoryItemStore(ItemStoreContract):
    def make_store(self):
        return InMemoryItemStore()

    def backdate_claim(self, store, item, by):
        store._records[(item.invoice_id, item.line_no)].claimed_at -= by


class TestInMemoryReferenceStore(ReferenceStoreContract):
    def make_store(self):
        return InMemoryReferenceStore()


class TestInMemoryAuditLog(AuditLogContract):
    def make_log(self):
        return InMemoryAuditLog()


class TestInMemoryCommandLog(CommandLogContract):
    def make_log(self):
        return InMemoryCommandLog()


class TestInMemoryRetentionLog(RetentionLogContract):
    def make_log(self):
        return InMemoryRetentionLog()


class TestInMemorySpendStore(SpendStoreContract):
    def make_store(self, now):
        return InMemorySpendStore(now=now)

    def another_handle(self, store, now):
        return store


def test_the_in_memory_spend_store_satisfies_its_port():
    assert isinstance(InMemorySpendStore(), ports.SpendStore)


class TestInMemoryLockService(LockServiceContract):
    def make_locks(self):
        return InMemoryLockService()


class TestInMemoryWaker(WakerContract):
    def make_waker(self):
        waker = InMemoryWaker()
        return waker, waker.wake


class TestInMemoryMetricsStore(MetricsStoreContract):
    def make_store(self):
        items = InMemoryItemStore()
        audit = InMemoryAuditLog()
        return InMemoryMetricsStore(items, audit), items, audit

    def backdate_predictions(self, store, item, by):
        for entry in store._records[(item.invoice_id, item.line_no)].predictions:
            entry["recorded_at"] -= by

    def make_spend_metrics(self, now):
        spend = InMemorySpendStore(now=now)
        return InMemoryMetricsStore(InMemoryItemStore(), InMemoryAuditLog(), spend), spend


class TestInMemoryOutputSink(OutputSinkContract):
    def make_sink(self):
        sink = InMemoryOutputSink()
        return sink, lambda: {k: v["final_category"] for k, v in sink.rows.items()}


@pytest.mark.parametrize(
    "adapter,port",
    [
        (InMemoryItemStore(), ports.ItemStore),
        (InMemoryReferenceStore(), ports.ReferenceStore),
        (InMemoryAuditLog(), ports.AuditLog),
        (InMemoryCommandLog(), ports.CommandLog),
        (InMemoryLockService(), ports.LockService),
        (InMemoryMetricsStore(InMemoryItemStore(), InMemoryAuditLog()), ports.MetricsStore),
    ],
    ids=[
        "ItemStore",
        "ReferenceStore",
        "AuditLog",
        "CommandLog",
        "LockService",
        "MetricsStore",
    ],
)
def test_adapter_satisfies_its_port(adapter, port):
    assert isinstance(adapter, port)


class _BrokenItemStore(InMemoryItemStore):
    def claim_pending(self, limit, *, states=(), order_by=None):
        candidates = [r for r in self._records.values() if r.state is ItemState.PENDING]
        return [r.item for r in candidates[:limit]]


def test_a_broken_adapter_fails_the_exclusivity_contract():
    contract = ItemStoreContract()
    contract.make_store = lambda: _BrokenItemStore()

    with pytest.raises(AssertionError):
        contract.test_concurrent_claimers_never_receive_the_same_item()


class _UntranslatedReferenceStore(InMemoryReferenceStore):
    def load_threshold_policy(self, policy, *, actor=None):
        try:
            super().load_threshold_policy(policy, actor=actor)
        except ports.StoreError as exc:
            raise ValueError(str(exc)) from exc

    def promote_threshold_policy(self, version, *, actor=None):
        try:
            super().promote_threshold_policy(version, actor=actor)
        except ports.UnknownVersion as exc:
            raise KeyError(str(exc)) from exc


@pytest.mark.parametrize(
    "contract_method",
    [
        "test_promoting_an_unknown_policy_version_raises",
        "test_reloading_an_existing_policy_version_is_refused",
        "test_an_invalid_policy_is_refused_on_load",
    ],
)
def test_an_adapter_that_leaks_backend_errors_fails_the_contract(contract_method):
    contract = ReferenceStoreContract()
    contract.make_store = lambda: _UntranslatedReferenceStore()

    with pytest.raises((ValueError, KeyError)):
        getattr(contract, contract_method)()


class _OverDeclaringItemStore(InMemoryItemStore):
    @property
    def capabilities(self):
        from einvoice.ports import StoreCapabilities

        return StoreCapabilities(
            atomic_multi_entity_write=True, ordered_claim=True, analytical_queries=False
        )

    def claim_pending(self, limit, *, states=(), order_by=None):
        return super().claim_pending(limit, states=states, order_by=None)


def test_an_over_declaring_adapter_fails_the_capability_honesty_contract():
    contract = ItemStoreContract()
    contract.make_store = lambda: _OverDeclaringItemStore()

    with pytest.raises(AssertionError, match="ordered_claim"):
        contract.test_declared_capabilities_match_observed_behaviour()


class _DoubleCountingItemStore(InMemoryItemStore):
    def requeue(self, item, *, max_retries):
        with self._lock:
            record = self._records[_key(item.invoice_id, item.line_no)]
            record.retry_count += 1
            record.state = (
                ItemState.FAILED if record.retry_count > max_retries else ItemState.PENDING
            )
            return record.state


def test_a_double_counting_adapter_fails_the_requeue_contract():
    contract = ItemStoreContract()
    contract.make_store = lambda: _DoubleCountingItemStore()

    with pytest.raises(AssertionError):
        contract.test_requeue_ignores_an_item_that_is_not_claimed()


class _CollidingCommandLog(InMemoryCommandLog):
    def start(self, command, *, arguments, actor, trigger, image_tag=None):
        super().start(
            command, arguments=arguments, actor=actor, trigger=trigger, image_tag=image_tag
        )
        return "0"


def test_a_command_log_with_colliding_handles_fails_the_contract():
    class Broken(CommandLogContract):
        def make_log(self):
            return _CollidingCommandLog()

    with pytest.raises(AssertionError, match="handles collided"):
        Broken().test_concurrent_starts_get_distinct_handles()


class _NullBlindMetricsStore(InMemoryMetricsStore):
    def tier_escalation(self, since=None):
        self._check(since)
        reached = escalated = 0
        for record in self._arrived_since(since):
            if record.result is None:
                continue
            reached += 1
            if record.result.final_source not in (None, "cache", "tier1"):
                escalated += 1
        return [TierEscalation(tier="tier1", reached=reached, escalated=escalated)]


def test_the_metrics_contract_catches_a_null_blind_escalation_rate():
    items = InMemoryItemStore()
    audit = InMemoryAuditLog()
    broken = _NullBlindMetricsStore(items, audit)

    class Broken(MetricsStoreContract):
        def make_store(self):
            return broken, items, audit

    with pytest.raises(AssertionError, match="the deferred item escalated"):
        Broken().test_escalation_counts_a_deferred_item_whose_final_source_is_null()


def test_the_contract_catches_a_sink_that_appends():
    class Appending(InMemoryOutputSink):
        def write(self, results):
            written = len(self.rows)
            for result in results:
                self.rows[(result.item.invoice_id, result.item.line_no, written)] = {}
                written += 1
            return WriteReceipt(written=len(results), sink="broken")

    sink = Appending()
    case = TestInMemoryOutputSink()
    case.make_sink = lambda: (sink, lambda: set(sink.rows))
    with pytest.raises(AssertionError):
        case.test_redelivering_the_same_results_leaves_one_record_each()


def test_the_contract_catches_a_sink_that_never_updates_a_redelivered_result():
    class InsertOnly(InMemoryOutputSink):
        def write(self, results):
            written = 0
            staged = dict(self.rows)
            for result in results:
                key = (result.item.invoice_id, result.item.line_no)
                if key not in staged:
                    staged[key] = {"final_category": result.final_category}
                written += 1
            self.rows = staged
            return WriteReceipt(written=written, sink="broken")

    sink = InsertOnly()
    case = TestInMemoryOutputSink()
    case.make_sink = lambda: (sink, lambda: {k: v["final_category"] for k, v in sink.rows.items()})
    with pytest.raises(AssertionError):
        case.test_a_redelivered_result_updates_its_own_record()


def test_the_contract_catches_a_sink_that_mutates_in_place():
    class MutatesInPlace(InMemoryOutputSink):
        def write(self, results):
            written = 0
            for result in results:
                key = (result.item.invoice_id, result.item.line_no)
                self.rows[key] = {"final_category": result.final_category}
                written += 1
            return WriteReceipt(written=written, sink="broken")

    sink = MutatesInPlace()
    case = TestInMemoryOutputSink()
    case.make_sink = lambda: (sink, lambda: {k: v["final_category"] for k, v in sink.rows.items()})
    with pytest.raises(AssertionError):
        case.test_a_failed_write_leaves_previously_published_content_unchanged()


class _StickyOnly(InMemoryItemStore):
    def unexported(self, limit, *, after=None):
        results = [
            replace(r.result, review=r.review, finalized_at=r.finalized_at)
            for r in self._records.values()
            if r.result is not None
            and r.state in TERMINAL_STATES
            and (r.exported_at is None or r.exported_at < r.finalized_at)
        ][:limit]
        return UnexportedBatch(results=results, cursor=None)


def test_a_cursor_walks_items_sharing_one_finalized_at_exactly_once():
    fixed = datetime(2026, 12, 1, 12, tzinfo=UTC)
    store = InMemoryItemStore(now=lambda: fixed)
    store.insert_items(_items(7))
    for item in store.claim_pending(7):
        store.record_result(_result(item, state=ItemState.DONE))

    seen = []
    after = None
    for _ in range(7):
        batch = store.unexported(3, after=after)
        if not batch.results:
            break
        seen.extend(r.item.invoice_id for r in batch.results)
        after = batch.cursor
    assert sorted(seen) == sorted(f"INV-{i}" for i in range(7))


def test_the_contract_catches_a_store_that_ignores_a_review():
    case = TestInMemoryItemStore()
    case.make_store = _StickyOnly
    with pytest.raises(AssertionError):
        case.test_a_review_after_an_export_re_offers_the_item()


def test_the_contract_catches_a_store_that_mishandles_export_clock_skew():
    case = TestInMemoryItemStore()
    case.make_store = _StickyOnly
    with pytest.raises(AssertionError):
        case.test_an_export_marker_earlier_than_finalization_still_withdraws_the_item()


class _UnconditionalReviewItemStore(InMemoryItemStore):
    def record_review(self, invoice_id, line_no, *, category, by, at, note=None):
        with self._lock:
            record = self._records.get(_key(invoice_id, line_no))
            if record is None:
                return False
            record.review = Review(category=category, by=by, at=at, note=note)
            record.state = ItemState.REVIEWED
            return True


def test_the_contract_catches_a_review_with_no_state_guard():
    case = TestInMemoryItemStore()
    case.make_store = _UnconditionalReviewItemStore
    with pytest.raises(AssertionError):
        case.test_record_review_refuses_an_item_not_awaiting_review()


class _ExportBlindItemStore(InMemoryItemStore):
    @staticmethod
    def _owes_export(record):
        return record.exported_at is None


def test_purge_export_blind_guard_keeps_a_reviewed_after_export_item():
    case = TestInMemoryItemStore()
    case.make_store = _ExportBlindItemStore
    with pytest.raises(AssertionError):
        case.test_purge_leaves_an_item_reviewed_after_its_export()


def test_purge_export_blind_guard_retains_an_item_that_never_recorded_a_decision():
    case = TestInMemoryItemStore()
    case.make_store = _ExportBlindItemStore
    with pytest.raises(AssertionError):
        case.test_purge_removes_an_item_that_never_recorded_a_decision()


class _UnboundedPurgeItemStore(InMemoryItemStore):
    def purge(self, before, *, states=(), limit=None, dry_run=False):
        return super().purge(before, states=states, limit=None, dry_run=dry_run)


def test_an_unbounded_purge_store_fails_the_limit_contract():
    case = TestInMemoryItemStore()
    case.make_store = _UnboundedPurgeItemStore
    with pytest.raises(AssertionError):
        case.test_purge_deletes_at_most_its_limit_oldest_first()


class _LyingDryRunItemStore(InMemoryItemStore):
    def purge(self, before, *, states=(), limit=None, dry_run=False):
        if not dry_run:
            return super().purge(before, states=states, limit=limit, dry_run=False)
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        allowed = set(states) if states else set(TERMINAL_STATES)
        allowed &= TERMINAL_STATES
        with self._lock:
            candidates = [
                record
                for record in self._records.values()
                if record.state in allowed and self._finished_before(record, before)
            ]
            candidates.sort(key=self._finished_at)
            if limit is not None:
                candidates = candidates[:limit]
            return PurgeOutcome(deleted=len(candidates), retained_unexported=0)


def test_a_lying_dry_run_store_fails_the_dry_run_contract():
    case = TestInMemoryItemStore()
    case.make_store = _LyingDryRunItemStore
    with pytest.raises(AssertionError):
        case.test_a_dry_run_reports_what_a_real_purge_would_delete_and_removes_nothing()


class _KindSelectiveAuditLog(InMemoryAuditLog):
    _RETAINED_KINDS: ClassVar[set[str]] = {"tier3_run", "janitor_run"}

    def purge(self, before, *, limit=None, dry_run=False):
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with self._lock:
            doomed = sorted(
                (
                    i
                    for i, e in enumerate(self._entries)
                    if e["kind"] in self._RETAINED_KINDS and e["recorded_at"] < before
                ),
                key=lambda i: self._entries[i]["recorded_at"],
            )
            if limit is not None:
                doomed = doomed[:limit]
            if not dry_run:
                for index in sorted(doomed, reverse=True):
                    del self._entries[index]
            return len(doomed)


def test_a_kind_selective_audit_log_fails_the_kind_blind_contract():
    case = TestInMemoryAuditLog()
    case.make_log = _KindSelectiveAuditLog
    with pytest.raises(AssertionError):
        case.test_purge_is_not_filtered_by_kind()
