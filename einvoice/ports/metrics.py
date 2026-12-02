from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from einvoice.metrics import (
    BacklogPoint,
    BandOutcome,
    CacheAdmission,
    CategoryCount,
    CategoryWeek,
    ConfidenceBin,
    FailedItem,
    FunnelRow,
    LlmSpend,
    ModelVersionSeen,
    ReviewCount,
    StateCount,
    ThroughputPoint,
    Tier3Outcome,
    TierEscalation,
)
from einvoice.ports.capabilities import StoreCapabilities


@runtime_checkable
class MetricsStore(Protocol):
    """Aggregate answers about what the pipeline did over a window.

    Read-only. Every method takes `since`, an inclusive lower bound, or None for
    all of recorded history. All but `cache_admission` return a list ordered as
    their docstring states; `cache_admission` returns one summed record. An
    implementation may assume the caller passes a timezone-aware datetime; a naive
    one is caller misuse, decided before the store is consulted, and raises
    `ValueError`.

    **`since` filters a different column in each method, and each method says
    which.** There is no single event timestamp here: an item's arrival, a
    prediction's production and an audit entry's occurrence are three clocks, and
    choosing the wrong one answers a different question without failing anything.

    **A counted window is made of UTC buckets.** Every method but
    `cache_admission`, `backlog_trend`, `reviews`, `tier3_outcomes`,
    `recent_failures` and `llm_spend` counts by bucket: the UTC hour, or the UTC
    day for a moment before the day 30 days before now (`metric_bucket`). Its
    window starts at the start of the bucket holding `since` (or `start`) and
    holds every bucket that starts before `until` (or `end`, or `now`), so it
    ends at the end of the bucket holding that bound, and a bound on a bucket's
    start is exclusive. `in_window` is the one definition.

    Two derivations are mandatory rather than stylistic, because the natural
    reading of each is wrong in a way no test result reveals:

    Escalation is counted where the tier decided: each prediction row records
    whether the item's `final_source`, as that same result recorded it, was
    another source, a NULL included, so a deferred, failed or low-confidence
    item counts its tiers as escalated. Deciding it later from the item's
    current `final_source` credits a tier-3 answer reached next week to the
    week tier 1 passed the item on, and a NULL compared by equality silently
    drops the deferred population.

    Item throughput is counted from items, not from prediction rows. An item served
    from cache records no prediction row at all, and neither does a numeric
    short-circuit or a failure before any tier ran, so counting items by prediction
    row omits the majority of finished work.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees.

        `analytical_queries` keeps the meaning `StoreCapabilities` gives it. A
        store answering these methods by walking every record it holds returns the
        same numbers as one evaluating a query, so a False flag costs latency and
        says nothing about correctness: the conformance contract is identical for
        both.
        """
        ...

    def funnel(self, since: datetime | None = None) -> list[FunnelRow]:
        """Finished items grouped by `final_source`, largest first.

        Filtered on the item's arrival.

        Counts items rather than prediction rows, so a cache-served item and a
        numeric short-circuit both appear; neither writes a prediction row, and the
        cache carries most of the traffic.

        **It does not account for every item in the window.** An item deferred to
        tier 3 and an item that failed both have no `final_source`, so neither has
        a row here. Shares sum to 1.0 across items that reached a source, up to
        floating-point error, not across the run. `states` is what answers where
        everything went, and the two totals differing by the deferred and failed
        counts is correct rather than a discrepancy. A source with no items is
        absent rather than present with zero.
        """
        ...

    def states(self, since: datetime | None = None) -> list[StateCount]:
        """Items grouped by lifecycle state, largest first, filtered on the item's
        arrival.

        Covers every item that arrived in the window, terminal or not - the
        in-flight and awaiting counts are the point.
        """
        ...

    def tier_escalation(
        self, since: datetime | None = None, until: datetime | None = None
    ) -> list[TierEscalation]:
        """Per tier, how many prediction rows it wrote and how many of those
        passed the item on, ordered tier1, tier2, tier3. `until`, when given,
        bounds the same timestamp `since` bounds, and must be timezone-aware.

        Filtered on the prediction's own timestamp, not the item's arrival: a tier-3
        pass runs long after the items it processes arrived, and filtering on
        arrival would credit its work to an earlier window.

        A tier that ran and declined still counts as reached: the record is the
        prediction row's existence, not whether its answer won. A retry writes
        new rows and counts again.
        """
        ...

    def band_outcomes(self, since: datetime | None = None) -> list[BandOutcome]:
        """Items grouped by `(threshold_band_id, state)`, band then state, filtered
        on the item's arrival.

        Items with no band recorded are omitted; a band is assigned during the
        cascade's prelude, so an item lacking one never reached classification.
        """
        ...

    def cache_admission(self, since: datetime | None = None) -> CacheAdmission:
        """Cache lookups summed across classify runs, filtered on when each run was
        recorded.

        Returns zeros rather than raising when nothing was recorded, since a window
        with no classify run is an ordinary state and not an error.
        """
        ...

    def backlog_trend(self, since: datetime | None = None) -> list[BacklogPoint]:
        """Recorded tier-3 backlog depth over time, oldest first, filtered on when
        each snapshot was taken.

        Points come from snapshots taken by a scheduled job, so the series is as
        dense as that job's schedule and has gaps wherever it did not run. It is
        not reconstructable after the fact: the count is of a state items leave.
        A window reaching back further than `BACKLOG_DETAIL`, or with no
        `since`, keeps only the last snapshot of each UTC hour, and one reaching
        back further than `BACKLOG_FULL_DETAIL` the last of each ten minutes, as
        `backlog_step` and `backlog_bucket` define them, so a long read of a
        once-a-minute series stays small.
        """
        ...

    def model_versions(self, since: datetime | None = None) -> list[ModelVersionSeen]:
        """Each version of each component in `VERSIONED_COMPONENTS` stamped on
        items finalized since `since`, with how many items carry it and the
        latest `finalized_at` among them.

        Ordered by component in `VERSIONED_COMPONENTS` order, then most recently
        seen first. This is what ran, not what is configured: a tier that has
        not finished an item in the window has no row, and two rows for one
        tier is a swap inside the window.
        """
        ...

    def reviews(self, since: datetime | None = None) -> ReviewCount:
        """Items whose review was recorded since `since`, and how many of those
        are already in the training corpus. Zeros, not an error, when none."""
        ...

    def throughput(self, since: datetime | None = None) -> list[ThroughputPoint]:
        """Items finalized per bucket since `since`, by `final_source`, oldest
        bucket first and sources alphabetical within one. A bucket is a UTC
        hour, or a UTC day beyond the hourly horizon.

        Buckets are truncated in UTC whatever the store's own time zone, so both
        adapters bucket one item identically. An item with no `final_source`
        is not counted. `finalized_at` is an item's first decision, so an item
        deferred to tier 3 is counted at the hour of its deferral.
        """
        ...

    def llm_spend(self, period: str) -> LlmSpend | None:
        """The LLM tier's spend in `period`, a UTC month written `YYYY-MM`, or
        None when the period has no spend row at all, which is how a deployment
        that never ran the LLM tier reads.

        `spent_usd` is the settled spend and `reserved_usd` the live
        reservations, the stale ones left out by the window `SpendStore` uses
        by default. `cap_usd` is always None here: the cap is configuration,
        not state, and the caller fills it. Not filtered by a window: a month's
        spend is a month's, whatever the report's own window. Raises
        `ValueError` for a period that is not `YYYY-MM`.
        """
        ...

    def tier3_outcomes(self, since: datetime | None = None) -> list[Tier3Outcome]:
        """Items the tier-3 passes recorded since `since` processed, per hour and
        by the state each item ended in, oldest hour first and states in code
        point order within an hour.

        Read from each pass's recorded `by_state`, so a pass's items count at the
        UTC hour the pass was recorded, not when each item finished. A pass that
        processed nothing, or recorded no `by_state`, adds no row, and a state
        whose count sums to zero has none.
        """
        ...

    def category_weeks(self, now: datetime) -> list[CategoryWeek]:
        """Items finalized with a category in the window from `now - 14d` to
        `now`, per category, the reviewer's category where the item was
        reviewed, split into this week and the previous one at the bucket
        holding `now - 7d`, which this week holds.

        Ordered by this week's count descending, then category. A category with
        items in neither week has no row. Raises ValueError for a naive `now`.
        """
        ...

    def recent_failures(self, limit: int) -> list[FailedItem]:
        """The `limit` most recent FAILED items, newest first by `finalized_at`,
        or by `arrived_at` where there is none. An item the janitor failed after
        exhausting its retries has no error, and a `finalized_at` only if it was
        deferred to tier 3 first, which dates it by that deferral. Ties break on
        `invoice_id` by code point, descending, then `line_no`. The description
        is taxpayer data. Raises ValueError for a negative limit."""
        ...

    def category_counts(self, start: datetime, end: datetime) -> list[CategoryCount]:
        """Items finalized in the window from `start` to `end` with a category the pipeline
        accepted, per category, ordered by category. The pipeline's own
        category, never a reviewer's: this measures what the models answer, so
        a correction must not move it. An item tier 3 decided is left out: its
        `finalized_at` dates its deferral, so a recent window would hold only
        the share tier 3 has caught up on, and a backlog would read as a shift.
        A category with no items has no row. Raises ValueError for a naive
        bound or an end before the start."""
        ...

    def confidence_bins(self, start: datetime, end: datetime) -> list[ConfidenceBin]:
        """Each tier's top confidence per prediction record produced in the
        window from `start` to `end`, counted into `CONFIDENCE_BINS` equal bins over [0, 1]
        (`confidence_bin` decides the bin, so 1.0 lands in the last), with the
        sum of the confidences in each bin. Every attempt counts, the same way
        `tier_escalation` counts work done rather than the decision kept. A
        record with no predictions has no top confidence and is not counted.
        A tier outside `TIER_ORDER` is not counted. Ordered tier1, tier2,
        tier3, then bin; an empty bin has no row. Raises
        ValueError for a naive bound or an end before the start."""
        ...
