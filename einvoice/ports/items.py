from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from einvoice.ports.capabilities import StoreCapabilities
from einvoice.types import (
    ClassificationResult,
    ExportCursor,
    HeldBatch,
    Item,
    ItemState,
    Prediction,
    PurgeOutcome,
    Resettlement,
    UnexportedBatch,
)

#: What a claim marks an item as, by the state it was claimed from. Tier-3 claims
#: are distinguishable because the janitor allows them a longer stall than tier
#: 1/2 work.
CLAIMED_STATE: Mapping[ItemState, ItemState] = MappingProxyType(
    {
        ItemState.PENDING: ItemState.PROCESSING,
        ItemState.AWAITING_TIER3: ItemState.TIER3_PROCESSING,
    }
)


def check_release_target(to: ItemState) -> None:
    """Refuse any `release_claims` target but `AWAITING_TIER3`, identically in every adapter."""
    if to is not ItemState.AWAITING_TIER3:
        raise ValueError(
            f"release_claims returns tier-3 claims to {ItemState.AWAITING_TIER3.value} only, "
            f"not {to}"
        )


#: The only legal values for `claim_pending`'s `order_by`. An adapter must
#: raise `ValueError` for anything outside this set, so a caller cannot pass a
#: key one adapter honours and another silently ignores.
#:
#: Restricted to `line_value` orderings only: the in-memory adapter only
#: implements a `line_value` comparison, not `arrived_at`, so admitting an
#: `arrived_at` key would make the two adapters disagree on order for
#: identical input while both still pass the shared conformance suite.
ORDER_BY_KEYS: tuple[str, ...] = ("line_value ASC", "line_value DESC")


@runtime_checkable
class ItemStore(Protocol):
    """Items, their lifecycle state, and their per-tier prediction history.

    One port rather than three, because these are transactionally coupled: an
    accepted classification advances an item's state *and* appends its prediction
    record, and an adapter able to do one without the other would let them drift.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees. Must reflect real behaviour."""
        ...

    def insert_items(self, items: Sequence[Item]) -> int:
        """Insert items as PENDING, returning how many were newly inserted.

        Must be **idempotent on the natural key** `(invoice_id, line_no)`: an item
        already present is skipped, not duplicated and not an error. This is what
        makes an at-least-once ingest safe.

        The return value counts only new rows, so a caller can distinguish "fresh
        work arrived" from "this delivery was already handled".
        """
        ...

    def claim_pending(
        self,
        limit: int,
        *,
        states: Sequence[ItemState] = (),
        order_by: str | None = None,
    ) -> list[Item]:
        """Atomically take up to `limit` items and mark them in-progress.

        The load-bearing guarantee: **two concurrent callers must never receive
        the same item.** It is what lets workers be replicated without any
        coordination, so an adapter that cannot provide it cannot be used with
        more than one worker.

        Selecting and marking must be one atomic step; reading then writing
        separately hands the same item to two workers under load.

        `order_by` must be `None` or one of `ORDER_BY_KEYS`; any other value is
        caller misuse and must raise `ValueError` before the store is touched.
        A supported value is honoured only when `capabilities.ordered_claim` is
        true - otherwise it may be ignored, and the caller must not rely on
        ordering.

        An item is marked according to `CLAIMED_STATE`, so a claim of tier-3 work
        is distinguishable from a claim of tier-1/2 work. A state absent from that
        mapping is not claimable.
        """
        ...

    def transition(self, item: Item, *, to: ItemState, expected: ItemState) -> bool:
        """Move an item to `to`, only if it is currently `expected`.

        Returns False if the item was not in `expected`, and must **not** apply
        the change in that case. A blind write would let a janitor requeue an item
        a worker had meanwhile finished, silently reprocessing it.
        """
        ...

    def record_result(self, result: ClassificationResult) -> None:
        """Persist a finished classification: final state, category and audit fields.

        Reflects the latest submission - once this returns, `get_result` yields
        exactly what was just recorded, replacing any earlier decision for this
        item.

        Predictions are appended as history, keyed by `(item, tier, attempt)`,
        with `attempt` derived from the item's retry count. A requeued item that
        is reclassified gets a new attempt, so its predictions accumulate rather
        than colliding with the earlier ones - which is what lets a proposed
        threshold change be evaluated against real past traffic. Recording the
        same result again with no intervening `requeue` reuses the same attempt
        and must not append its predictions twice.

        Must persist the acceptance context (threshold band and policy version) so
        a past decision stays explainable after the policy has since changed, even
        for an item this store never saw `insert_items` for.
        """
        ...

    def record_results(self, results: Sequence[ClassificationResult]) -> None:
        """Persist a chunk of finished classifications as one atomic unit.

        Must leave the store exactly as calling `record_result` on each result,
        in the order given, would - including a result for an item this store
        never saw, and an item that appears twice, whose later result wins while
        its first result's predictions are the ones kept at that attempt.

        Must be atomic: if it raises, none of the results is recorded, so a
        chunk's claims stay in their claimed state for the janitor to requeue
        rather than half of them being finished. A result `record_result` would
        refuse makes the whole call refuse before anything is written.

        An empty sequence is a no-op. This is the write the classify and tier-3
        jobs make once per chunk; `record_result` is its single-item form.

        Must raise `StoreUnavailable` when the store cannot be reached, rather
        than its backend's own error, so the jobs stop instead of retrying the
        chunk one result at a time against a store none of them can reach.
        """
        ...

    def append_predictions(
        self, item: Item, tier: str, predictions: Sequence[Prediction], *, attempt: int = 1
    ) -> None:
        """Append one tier's output, whether or not that tier won.

        Append-only: history must survive retries, since it is what allows a
        proposed threshold change to be evaluated against real past traffic.
        """
        ...

    def get_result(self, invoice_id: str, line_no: int) -> ClassificationResult | None:
        """The recorded classification for an item, or None if none is recorded.

        "Not yet recorded" is not the same as "not yet in a terminal state". An
        item deferred to tier 3 has a decision recorded against it and must be
        returned; None means no `record_result` has landed for it.

        Must return the acceptance context as recorded, not as currently
        configured.
        """
        ...

    def predictions(self, invoice_id: str, line_no: int) -> list[Mapping[str, Any]]:
        """Every prediction recorded for an item, oldest first.

        Includes tiers that did not win, which is what makes retrospective
        threshold analysis possible.
        """
        ...

    def tier_predictions(
        self, items: Sequence[Item]
    ) -> dict[tuple[str, int], dict[str, list[Prediction]]]:
        """Each item's stored predictions per tier, keyed by `(invoice_id, line_no)`.

        Scoped exactly as `get_result` scopes them: to the item's single latest
        attempt, so a tier that ran only in an earlier attempt is absent. A
        later tier reads these as the earlier tiers' candidates, and one from a
        superseded attempt is not what the item's current state was decided on.

        Must answer every item in one round trip, since a tier-3 pass asks for
        a whole claim at once. An item with no stored predictions, or unknown
        to the store, is absent from the answer rather than an error.
        """
        ...

    def tier_model_versions(self, items: Sequence[Item]) -> dict[tuple[str, int], dict[str, str]]:
        """The model version each stored tier ran under, scoped as `tier_predictions` is.

        Keyed by `(invoice_id, line_no)`, then tier, over the item's single
        latest attempt. A later pass that seeds an earlier tier's predictions
        seeds its version with them, so the decision it records still names
        the model whose confidence it used. A tier stored with no version, an
        item with no stored predictions and an unknown item are all absent.

        Must answer every item in one round trip.
        """
        ...

    def release_claims(self, items: Sequence[Item], *, to: ItemState) -> int:
        """Return claimed tier-3 items to `to`, without spending a retry.

        Acts only on items in `TIER3_PROCESSING`; any other state, or an item
        unknown to the store, is left alone. Returns how many were moved.

        Unlike `requeue`, this must not touch the retry count: a release says
        the deployment behind the tier could not answer, which is no fault of
        the item, and counting it would fail every item in a backlog after
        enough outages. The attempt a later `record_result` derives is
        therefore unchanged too, so the predictions the earlier tiers stored
        stay in the latest attempt.

        `to` must be `AWAITING_TIER3`, the only state a tier-3 claim came
        from; anything else is caller misuse and raises `ValueError`, through
        `check_release_target`, before the store is touched.
        """
        ...

    def refresh_claims(self, items: Sequence[Item]) -> int:
        """Restart the stall clock of claims the caller still holds.

        Sets the claim time of each item still in a claimed state to now, so
        `find_stuck` measures from this call rather than from the claim. Any
        other state, or an item unknown to the store, is left alone. Returns
        how many were refreshed.

        A long tier-3 pass calls this for its whole batch on a timer, so a
        peer's janitor does not requeue work still being answered. It must be
        one cheap statement for the batch, and must not change state, retry
        count or attempt.
        """
        ...

    def find_stuck(self, older_than: timedelta, *, states: Sequence[ItemState] = ()) -> list[Item]:
        """Items claimed longer ago than `older_than` and never finished.

        Must return only items in **non-terminal** states. Returning a finished
        item would have the janitor resurrect completed work.

        `states` narrows the search, which the janitor needs because its stall
        threshold differs by state: tier-3 inference is legitimately slow, and one
        threshold for both would either kill live LLM work or leave tier-1 items
        stalled for the length of the tier-3 allowance. Empty means every claimed
        state.
        """
        ...

    def requeue(self, item: Item, *, max_retries: int) -> ItemState:
        """Return a stuck item to PENDING, or FAIL it once its retries are spent.

        Returns the resulting state. Counting the retry and moving the item must be
        one atomic step, or two janitor replicas double-count the same claim.

        Must act **only on a claimed item**. For an item in any other state this is
        a no-op returning its current state, which is what makes a concurrent
        second janitor harmless rather than a way to burn through the retry budget.

        An item with no record at all has no claim to release either, and is
        reported as FAILED rather than PENDING - there is no retry budget to spend
        on work that was never queued.
        """
        ...

    def purge(
        self,
        before: datetime,
        *,
        states: Sequence[ItemState] = (),
        limit: int | None = None,
        dry_run: bool = False,
    ) -> PurgeOutcome:
        """Delete finished items older than `before`, reporting what went and what stayed.

        Must delete an item's predictions along with it, leaving no orphans. Must
        never delete an item in a non-terminal state, however old - age is not
        evidence that work is done.

        Must never delete an item that still owes a sink an answer, however old.
        An item owes one under exactly the conditions `unexported` admits on: a
        decision is recorded, and it was either never exported or was reviewed
        after it was exported. Such items are counted in `retained_unexported`
        rather than refused, because a refusal would let one item nothing ever
        exports end retention for the whole store. An item with no decision
        recorded has nothing to publish and is purgeable on age alone, which is
        what keeps an item failed before any tier ran from accumulating forever.

        `retained_unexported` is a level, not a flow: it counts what this call
        left behind, so a caller looping over chunks reports the last call's
        value rather than a sum of them.

        `limit` bounds how many items one call may delete, so a large backlog
        can be drained in bounded transactions. A call is all-or-nothing over
        what it deletes; a caller loops until `deleted` is zero, and a failed
        call leaves the calls before it committed. A limited call must take the
        oldest first, by the same timestamp `before` is measured against, so a
        run that stops early leaves the least overdue items and two adapters
        cannot disagree about which items a truncated run removed. `None` means
        no bound.

        A `limit` of zero or less is caller misuse, decided without consulting
        the store, and raises `ValueError`: it is indistinguishable from
        "nothing left" to a caller looping until `deleted` is zero, which ends
        that loop with work outstanding.

        `dry_run` must report exactly what the same call with `dry_run=False`
        would delete, and must change nothing. Counting with a different
        predicate than the delete uses reports a number no run produces, which
        is the only failure mode a dry run has.
        """
        ...

    def unexported(self, limit: int, *, after: ExportCursor | None = None) -> UnexportedBatch:
        """Up to `limit` finished items whose current answer a sink has not taken.

        An item qualifies when it is in a terminal state and either was never
        exported or was reviewed after it was exported. Those are the only two
        ways an item can owe a sink an answer: `finalized_at` is sticky, so a
        first decision never moves, and a terminal item cannot be reclassified
        because nothing may return it to `PENDING`.

        Items reviewed after their export come first, oldest export first by
        `(exported_at, id)`, then never-exported items oldest finalized first
        by `(finalized_at, id)`, both ascending; `id` breaks ties so the order
        is total and two adapters agree on it. This backs a job called with a
        `limit`: against a backlog bigger than the limit, an adapter that does
        not order by finalization time can leave an old item behind
        indefinitely while a correctly ordered one always drains it
        eventually. Corrections go first because they are few, so they can
        never crowd out new items, while a sustained stream of new items
        could crowd out corrections indefinitely.

        `UnexportedBatch.cursor` is the `(finalized_at, id)` of the last
        never-exported item returned, or `None` when the batch holds none.
        Passed back as `after`, it restricts the never-exported items to those
        strictly after it in `(finalized_at, id)` order, so a drain need not
        re-walk entries it already exported; items owed through a review are
        not restricted by it. A caller must not trust a cursored read to prove
        nothing is owed: an item can become owed behind the cursor, since tier 3
        finishing an item keeps the `finalized_at` tier 1 gave it. Only a read
        without `after` that comes back empty proves the queue empty. `id` is
        the adapter's own row identity rendered as text; a cursor is only
        meaningful to the store that returned it.

        Deliberately not a claim. `claim_pending` locks because classification is
        expensive and duplicated work is waste; export is cheap, and `OutputSink`
        already requires every sink to tolerate re-delivery. Locking would buy
        only efficiency, at the price of holding a transaction open across a
        write to another system. Two replicas may therefore offer the same item
        at once, and the sink's upsert absorbs it.

        Every returned result carries an empty `tier_predictions`, deliberately:
        nothing an `OutputSink` writes reads that field, and populating it would
        cost a per-item query this method exists to avoid. This is stated here
        rather than left implicit, because a silently empty field would read as
        "this item had no tier predictions", which is a different and false
        claim.
        """
        ...

    def mark_exported(
        self,
        refs: Sequence[tuple[str, int]],
        *,
        at: datetime,
        offered: Sequence[ItemState] | None = None,
    ) -> int:
        """Record that a sink took these items, returning how many were marked.

        Called only after a sink returns a receipt, never before: a crash in
        between re-offers the items, which is harmless, while the reverse order
        would drop them silently.

        A ref matching no stored item is skipped, not an error, and does not
        count toward the return value: this marks what exists and reports
        exactly that.

        `offered`, when given, is aligned with `refs` and names the state each
        item had when `unexported` read it. An item whose state has moved
        since - a review, a ruling, a `resettle` landing between the read and
        this mark - is left unmarked and so stays owed: the sink took its old
        answer, and marking it would withhold the new one forever.
        """
        ...

    def held_low_confidence(self, limit: int, *, after: str | None = None) -> HeldBatch:
        """Unreviewed `LOW_CONFIDENCE` items with the predictions they were held on.

        At most `limit` items, in an order that is stable across calls, starting
        after the opaque `after` cursor a previous batch returned; the batch's
        own `cursor` names its last item, and is None only when the batch is
        empty. An item a review or ruling has touched is never offered.

        Each item carries every tier's predictions from that tier's own latest
        attempt, and the model version recorded with them, so a requeue between
        two tiers cannot drop the earlier tier's answer. `thresholds` is what
        the item was last held to.
        """
        ...

    def resettle(self, changes: Sequence[Resettlement]) -> list[tuple[str, int]]:
        """Accept a stored answer for items a policy left `LOW_CONFIDENCE`.

        Each item still `LOW_CONFIDENCE` and unreviewed becomes `DONE` with the
        change's category, confidence, source tier and thresholds, as if that
        tier had cleared its bar when it answered. Its `finalized_at` becomes
        now, since that is when the decision was recorded, and it is owed a
        sink again. Its predictions' escalation is recomputed from the new
        source. Returns the `(invoice_id, line_no)` of each item it moved; one
        that has moved on since it was read is skipped, not an error, so a
        review always wins.
        """
        ...

    def record_review(
        self,
        invoice_id: str,
        line_no: int,
        *,
        category: str | None = None,
        out_of_scope_reason: str | None = None,
        by: str,
        at: datetime,
        note: str | None = None,
    ) -> bool:
        """Record a human's decision on an item: a category, or out of scope.

        Exactly one of `category` and `out_of_scope_reason` must be given;
        both or neither raises `ValueError` before the store is consulted.

        A category moves the item to REVIEWED. Returns False if the item is
        not in one of `REVIEWABLE_STATES` (LOW_CONFIDENCE, or OUT_OF_SCOPE where
        an intake pattern may have misfired on a real purchase), and also if no
        item exists at this ref - it is the same refusal either way, and neither
        case creates a record. Does not validate `category` against a taxonomy:
        the store has no taxonomy, so that check belongs to the caller and is
        done in `review submit`.

        An out-of-scope reason moves the item to OUT_OF_SCOPE, and is accepted
        only from `RULABLE_OUT_OF_SCOPE_STATES` (LOW_CONFIDENCE): an item an
        intake rule already ruled out of scope carries the pipeline's reason,
        which a second ruling would have to overwrite. The `Review` then
        carries the reason and no category, and the item stays reviewable, so a
        later category review replaces the ruling. Such a review is never
        offered by `pending_reviews` and never recorded by `record_examples`:
        a line that is not a purchase teaches the corpus nothing about
        categories. `unexported` re-offers it like any review. Does not
        validate the reason either; `review submit` does.

        The pipeline's own `final_category`, `final_confidence` and
        `out_of_scope_reason` are left untouched, so the record keeps both what
        the cascade concluded and what a human decided instead: an item a
        reviewer ruled out of scope reports the reviewer's reason on its
        `Review`, never as the result's own `out_of_scope_reason`.
        """
        ...

    def review_queue(
        self, limit: int, *, bands: Sequence[str] | None = None
    ) -> Sequence[ClassificationResult]:
        """Up to `limit` items awaiting a human decision, for a review sheet.

        Only `LOW_CONFIDENCE` items, highest `line_value` first with an item
        whose value is unknown ahead of every valued one - the order the
        review-queue index already keeps, so the costliest mistakes are put in
        front of a reviewer first. Ties break on `(invoice_id, line_no)` so a
        repeated export lists the same lines in the same order.

        `bands`, when given, keeps only items whose recorded threshold band is
        one of them; an empty sequence keeps none. None keeps every band.

        Every returned result carries its `tier_predictions`, scoped as
        `tier_predictions` scopes them, since the sheet shows what each tier
        suggested. Read-only: nothing is claimed or marked, so two exports of
        an unchanged queue return the same lines.
        """
        ...

    def pending_reviews(self, limit: int) -> Sequence[ClassificationResult]:
        """Up to `limit` reviewed items not yet copied into the training corpus.

        An item qualifies once a human has recorded a review and no training
        example references it yet. "Not yet harvested" is answered against
        the corpus itself rather than a second flag on the item, since a flag
        and the corpus it describes can drift out of agreement; a harvest
        that already recorded an item must not offer it again.

        Must return oldest reviewed first, ordered by the review's `at`
        ascending, for the same reason `unexported` orders by finalization
        time: this backs a job called with a `limit`, and an unordered
        adapter can leave an old review behind indefinitely under sustained
        backlog while a correctly ordered one always drains it.

        Every returned result carries its `Review` - what the corpus must
        learn from - never just the pipeline's own answer.
        """
        ...

    def has_pending(self) -> bool:
        """Whether `claim_pending()` with no states would return anything.

        Answers existence only, so an adapter can serve it from an index probe;
        a count is a scan on a table that grows between purges. The worker
        loop asks this every iteration.
        """
        ...

    def has_awaiting_tier3(self) -> bool:
        """Whether an item waits in `AWAITING_TIER3`. Existence only, as above."""
        ...

    def has_unexported(self) -> bool:
        """Whether `unexported(1)` would return anything.

        Must use the same admission `unexported` uses, so the two cannot
        disagree about whether a sink is owed an answer.
        """
        ...

    def has_pending_reviews(self) -> bool:
        """Whether `pending_reviews(1)` would return anything. Same admission."""
        ...

    def record_examples(
        self, results: Sequence[ClassificationResult], *, source: str, taxonomy_version: str
    ) -> int:
        """Copy each result's human-reviewed category into the training corpus.

        Returns how many examples were newly added. A result already
        represented in the corpus is skipped rather than duplicated, which is
        what lets a harvest job run on a timer without growing the corpus on
        a rerun that sees the same item again. A result carrying no `Review`,
        or a `Review` with no category (an out-of-scope ruling), is skipped
        rather than treated as caller misuse, since a caller may pass
        `pending_reviews`'s own output back here unfiltered.

        Must record the review's category, never `final_category` - the
        corpus exists to teach the model what it got wrong, and recording the
        pipeline's own answer would train it to repeat the error.

        `taxonomy_version` is the version the category was just validated
        against - the caller's currently active taxonomy - and every example
        this call records is stamped with it. Must not fall back to a
        result's own `taxonomy_version`: that is the version the item was
        classified under, which a promotion between classification and
        harvest can leave stale, pairing a category with a taxonomy version
        it was never valid in.
        """
        ...

    def example_count(self) -> int:
        """How many training examples the store holds.

        A reader for the conformance suite: asserting on the corpus without
        it means reaching into an adapter's internals, which makes the
        contract adapter-specific and so no longer a contract.
        """
        ...

    def example_categories(self) -> list[str]:
        """Every recorded example's category, oldest first."""
        ...

    def example_taxonomy_versions(self) -> list[str]:
        """Every recorded example's taxonomy version, oldest first."""
        ...
