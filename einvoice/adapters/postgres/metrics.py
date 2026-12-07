from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from psycopg.rows import dict_row

from einvoice.adapters.postgres.items import POSTGRES_CAPABILITIES
from einvoice.llm.spend import DEFAULT_STALE_AFTER, check_period
from einvoice.metrics import (
    BACKLOG_ORIGIN,
    CACHE_RUN_KINDS,
    TIER_ORDER,
    VERSIONED_COMPONENTS,
    WEEK,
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
    backlog_step,
    check_aware,
    check_since,
    check_window,
)
from einvoice.ports import StoreCapabilities
from einvoice.types import ItemState

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

_FUNNEL_SQL = """
    SELECT key[2] AS source, sum(items)::bigint AS items
      FROM metric_window('items', %(since)s::timestamptz, NULL)
     WHERE key[2] IS NOT NULL
     GROUP BY 1
    HAVING sum(items) <> 0
    """

_ITEM_COUNTS_SQL = """
    SELECT false AS in_flight, key[1] AS state, key[3] AS band_id, sum(items)::bigint AS items
      FROM metric_window('items', %(since)s::timestamptz, NULL)
     GROUP BY 2, 3
    UNION ALL
    SELECT true, state::text, threshold_band_id, count(*)
      FROM invoice_items
     WHERE state IN ('PROCESSING', 'TIER3_PROCESSING')
       AND (%(since)s::timestamptz IS NULL
            OR arrived_at >= metric_bucket(%(since)s::timestamptz))
     GROUP BY 2, 3
    """

_TIER_ESCALATION_SQL = """
    SELECT key[1] AS tier, sum(items)::bigint AS reached,
           COALESCE(sum(items) FILTER (WHERE key[3] = 'true'), 0)::bigint AS escalated
      FROM metric_window('predictions', %(since)s::timestamptz, %(until)s::timestamptz)
     WHERE key[1] = ANY(%(tiers)s::text[])
     GROUP BY 1
    HAVING sum(items) <> 0
    """

_CONFIDENCE_BINS_SQL = """
    SELECT key[1] AS tier, key[2]::int AS bin, sum(items)::bigint AS items,
           sum(total) AS confidence_sum
      FROM metric_window('predictions', %(start)s::timestamptz, %(end)s::timestamptz)
     WHERE key[1] = ANY(%(tiers)s::text[]) AND key[2] IS NOT NULL
     GROUP BY 1, 2
    HAVING sum(items) <> 0
    """

_THROUGHPUT_SQL = """
    SELECT hour, key[1] AS source, sum(items)::bigint AS items
      FROM metric_window('finalized', %(since)s::timestamptz, NULL)
     WHERE key[1] IS NOT NULL
     GROUP BY 1, 2
    HAVING sum(items) <> 0
    """

_CATEGORY_WEEKS_SQL = """
    SELECT COALESCE(key[3], key[2]) AS category,
           COALESCE(sum(items) FILTER (
               WHERE hour >= metric_bucket(%(week)s::timestamptz)), 0)::bigint AS this_week,
           COALESCE(sum(items) FILTER (
               WHERE hour < metric_bucket(%(week)s::timestamptz)), 0)::bigint AS previous_week
      FROM metric_window('finalized', %(fortnight)s::timestamptz, %(now)s::timestamptz)
     WHERE COALESCE(key[3], key[2]) IS NOT NULL
     GROUP BY 1
    HAVING sum(items) <> 0
    """

_CATEGORY_COUNTS_SQL = """
    SELECT key[2] AS category, sum(items)::bigint AS items
      FROM metric_window('finalized', %(start)s::timestamptz, %(end)s::timestamptz)
     WHERE key[2] IS NOT NULL
       AND key[1] IS DISTINCT FROM 'tier3'
     GROUP BY 1
    HAVING sum(items) <> 0
     ORDER BY key[2] COLLATE "C"
    """

_MODEL_VERSIONS_SQL = """
    SELECT key[1] AS component, key[2] AS version, sum(items)::bigint AS items,
           max(last_seen) AS last_seen
      FROM metric_window('versions', %(since)s::timestamptz, NULL)
     GROUP BY 1, 2
    HAVING sum(items) <> 0
    """

_BACKLOG_SQL = """
    SELECT occurred_at, (payload->>'awaiting_tier3')::int AS awaiting_tier3
      FROM audit_entries
     WHERE kind = 'backlog_snapshot'
       AND (%(since)s::timestamptz IS NULL
            OR occurred_at >= %(since)s::timestamptz)
     ORDER BY occurred_at, id
    """

_THINNED_BACKLOG_SQL = """
    SELECT occurred_at, awaiting_tier3
      FROM (
            SELECT DISTINCT ON (date_bin(%(step)s::interval, occurred_at, %(origin)s::timestamptz))
                   occurred_at, id, (payload->>'awaiting_tier3')::int AS awaiting_tier3
              FROM audit_entries
             WHERE kind = 'backlog_snapshot'
               AND (%(since)s::timestamptz IS NULL
                    OR occurred_at >= %(since)s::timestamptz)
             ORDER BY date_bin(%(step)s::interval, occurred_at, %(origin)s::timestamptz),
                      occurred_at DESC, id DESC
           ) AS last_of_each_step
     ORDER BY occurred_at, id
    """

_LLM_SPEND_SQL = """
    SELECT count(*) AS entries,
           COALESCE(SUM(actual_usd) FILTER (WHERE settled_at IS NOT NULL), 0) AS settled,
           COALESCE(SUM(amount_usd) FILTER (
               WHERE settled_at IS NULL AND created_at > %(horizon)s::timestamptz
           ), 0) AS live
      FROM llm_spend
     WHERE period = %(period)s
    """

_REVIEWS_SQL = """
    SELECT count(*) AS reviewed,
           count(*) FILTER (WHERE EXISTS (
               SELECT 1 FROM reviewed_examples e WHERE e.item_id = i.id
           )) AS harvested
      FROM invoice_items i
     WHERE i.reviewed_at IS NOT NULL
       AND (%(since)s::timestamptz IS NULL
            OR i.reviewed_at >= %(since)s::timestamptz)
    """

_TIER3_OUTCOMES_SQL = """
    SELECT date_trunc('hour', a.occurred_at AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour,
           s.key AS state, sum(s.value::bigint) AS items
      FROM audit_entries a
     CROSS JOIN LATERAL jsonb_each_text(a.payload->'by_state') AS s
     WHERE a.kind = 'tier3_run'
       AND jsonb_typeof(a.payload->'by_state') = 'object'
       AND (%(since)s::timestamptz IS NULL
            OR a.occurred_at >= %(since)s::timestamptz)
     GROUP BY 1, s.key
    HAVING sum(s.value::bigint) > 0
     ORDER BY 1, s.key COLLATE "C"
    """

_RECENT_FAILURES_SQL = """
    SELECT invoice_id, line_no, description, error_message, arrived_at, finalized_at
      FROM invoice_items
     WHERE state = 'FAILED'
     ORDER BY COALESCE(finalized_at, arrived_at) DESC, invoice_id DESC, line_no DESC
     LIMIT %(limit)s
    """

_QUEUES_OF_IN_FLIGHT = {
    str(ItemState.PROCESSING): str(ItemState.PENDING),
    str(ItemState.TIER3_PROCESSING): str(ItemState.AWAITING_TIER3),
}


class PostgresMetricsStore:
    def __init__(self, pool: ConnectionPool, now: Callable[[], datetime] | None = None) -> None:
        self._pool = pool
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def _query(self, sql: str, params: dict) -> list[dict]:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(sql, params).fetchall()

    def funnel(self, since: datetime | None = None) -> list[FunnelRow]:
        check_since(since)
        rows = sorted(
            self._query(_FUNNEL_SQL, {"since": since}), key=lambda r: (-r["items"], r["source"])
        )
        total = sum(row["items"] for row in rows)
        return [
            FunnelRow(
                source=row["source"],
                items=row["items"],
                share=row["items"] / total if total else 0.0,
            )
            for row in rows
        ]

    def _item_counts(self, since: datetime | None) -> Counter[tuple[str, str | None]]:
        counts: Counter[tuple[str, str | None]] = Counter()
        for row in self._query(_ITEM_COUNTS_SQL, {"since": since}):
            if row["in_flight"]:
                counts[(_QUEUES_OF_IN_FLIGHT[row["state"]], row["band_id"])] -= row["items"]
            counts[(row["state"], row["band_id"])] += row["items"]
        return counts

    def states(self, since: datetime | None = None) -> list[StateCount]:
        check_since(since)
        totals: Counter[str] = Counter()
        for (state, _), n in self._item_counts(since).items():
            totals[state] += n
        return [
            StateCount(state=state, items=n)
            for state, n in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
            if n
        ]

    def tier_escalation(
        self, since: datetime | None = None, until: datetime | None = None
    ) -> list[TierEscalation]:
        check_since(since)
        if until is not None:
            check_aware("until", until)
        rows = self._query(
            _TIER_ESCALATION_SQL,
            {"since": since, "until": until, "tiers": list(TIER_ORDER)},
        )
        by_tier = {row["tier"]: row for row in rows}
        return [
            TierEscalation(
                tier=tier,
                reached=by_tier[tier]["reached"],
                escalated=by_tier[tier]["escalated"],
            )
            for tier in TIER_ORDER
            if tier in by_tier
        ]

    def band_outcomes(self, since: datetime | None = None) -> list[BandOutcome]:
        check_since(since)
        return [
            BandOutcome(band_id=band, state=state, items=n)
            for (state, band), n in sorted(
                self._item_counts(since).items(), key=lambda kv: (kv[0][1] or "", kv[0][0])
            )
            if band is not None and n
        ]

    def cache_admission(self, since: datetime | None = None) -> CacheAdmission:
        check_since(since)
        row = self._query(
            """
            SELECT coalesce(sum((payload->'cache'->>'lookups')::bigint), 0) AS lookups,
                   coalesce(sum((payload->'cache'->>'hits')::bigint), 0) AS hits,
                   coalesce(sum((payload->'cache'->>'admitted')::bigint), 0) AS admitted,
                   coalesce(sum((payload->'cache'->>'rejected_weak')::bigint), 0)
                       AS rejected_weak,
                   coalesce(sum((payload->'cache'->>'rejected_context')::bigint), 0)
                       AS rejected_context
              FROM audit_entries
             WHERE kind = ANY(%(cache_kinds)s)
               AND (%(since)s::timestamptz IS NULL
                    OR occurred_at >= %(since)s::timestamptz)
            """,
            {"since": since, "cache_kinds": list(CACHE_RUN_KINDS)},
        )[0]
        return CacheAdmission(
            lookups=int(row["lookups"]),
            hits=int(row["hits"]),
            admitted=int(row["admitted"]),
            rejected_weak=int(row["rejected_weak"]),
            rejected_context=int(row["rejected_context"]),
        )

    def backlog_trend(self, since: datetime | None = None) -> list[BacklogPoint]:
        check_since(since)
        step = backlog_step(since, self._now())
        sql = _BACKLOG_SQL if step is None else _THINNED_BACKLOG_SQL
        params = {"since": since, "step": step, "origin": BACKLOG_ORIGIN}
        return [
            BacklogPoint(at=row["occurred_at"], awaiting_tier3=row["awaiting_tier3"])
            for row in self._query(sql, params)
        ]

    def model_versions(self, since: datetime | None = None) -> list[ModelVersionSeen]:
        check_since(since)
        rows = self._query(
            _MODEL_VERSIONS_SQL,
            {"since": since},
        )
        found = [
            ModelVersionSeen(
                component=row["component"],
                version=row["version"],
                items=row["items"],
                last_seen=row["last_seen"],
            )
            for row in rows
        ]
        return sorted(
            found,
            key=lambda r: (
                VERSIONED_COMPONENTS.index(r.component),
                -r.last_seen.timestamp(),
                r.version,
            ),
        )

    def reviews(self, since: datetime | None = None) -> ReviewCount:
        check_since(since)
        [row] = self._query(
            _REVIEWS_SQL,
            {"since": since},
        )
        return ReviewCount(reviewed=row["reviewed"], harvested=row["harvested"])

    def llm_spend(self, period: str) -> LlmSpend | None:
        check_period(period)
        [row] = self._query(
            _LLM_SPEND_SQL,
            {"period": period, "horizon": self._now() - DEFAULT_STALE_AFTER},
        )
        if not row["entries"]:
            return None
        return LlmSpend(spent_usd=float(row["settled"]), reserved_usd=float(row["live"]))

    def throughput(self, since: datetime | None = None) -> list[ThroughputPoint]:
        check_since(since)
        points = [
            ThroughputPoint(
                hour=row["hour"].astimezone(UTC), source=row["source"], items=row["items"]
            )
            for row in self._query(_THROUGHPUT_SQL, {"since": since})
        ]
        return sorted(points, key=lambda p: (p.hour, p.source))

    def tier3_outcomes(self, since: datetime | None = None) -> list[Tier3Outcome]:
        check_since(since)
        rows = self._query(_TIER3_OUTCOMES_SQL, {"since": since})
        return [
            Tier3Outcome(
                hour=row["hour"].astimezone(UTC),
                state=row["state"],
                items=int(row["items"]),
            )
            for row in rows
        ]

    def category_weeks(self, now: datetime) -> list[CategoryWeek]:
        check_aware("now", now)
        rows = self._query(
            _CATEGORY_WEEKS_SQL,
            {"now": now, "week": now - WEEK, "fortnight": now - 2 * WEEK},
        )
        found = [
            CategoryWeek(
                category=row["category"],
                this_week=row["this_week"],
                previous_week=row["previous_week"],
            )
            for row in rows
        ]
        return sorted(found, key=lambda r: (-r.this_week, r.category))

    def recent_failures(self, limit: int) -> list[FailedItem]:
        if limit < 0:
            raise ValueError("limit must not be negative")
        rows = self._query(
            _RECENT_FAILURES_SQL,
            {"limit": limit},
        )
        return [
            FailedItem(
                invoice_id=row["invoice_id"],
                line_no=row["line_no"],
                description=row["description"],
                error=row["error_message"],
                arrived_at=row["arrived_at"],
                finalized_at=row["finalized_at"],
            )
            for row in rows
        ]

    def category_counts(self, start: datetime, end: datetime) -> list[CategoryCount]:
        check_window(start, end)
        rows = self._query(_CATEGORY_COUNTS_SQL, {"start": start, "end": end})
        return [CategoryCount(category=row["category"], items=row["items"]) for row in rows]

    def confidence_bins(self, start: datetime, end: datetime) -> list[ConfidenceBin]:
        check_window(start, end)
        rows = self._query(
            _CONFIDENCE_BINS_SQL,
            {"start": start, "end": end, "tiers": list(TIER_ORDER)},
        )
        found = [
            ConfidenceBin(
                tier=row["tier"],
                bin=row["bin"],
                items=row["items"],
                confidence_sum=float(row["confidence_sum"]),
            )
            for row in rows
        ]
        return sorted(found, key=lambda r: (TIER_ORDER.index(r.tier), r.bin))
