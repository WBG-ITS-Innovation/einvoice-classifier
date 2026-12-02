from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from einvoice.metrics import (
    BacklogPoint,
    ThroughputPoint,
    Tier3Outcome,
    thinned_backlog,
    utc_day,
    utc_hour,
)

COUNT_AXIS = alt.Axis(format="d", tickMinStep=1)
MARKED_POINTS = 48


def _points(count: int) -> alt.OverlayMarkDef | bool:
    return alt.OverlayMarkDef(size=64) if count <= MARKED_POINTS else False


TIER3_OUTCOMES = {"DONE": "Decided", "LOW_CONFIDENCE": "Low confidence", "FAILED": "Failed"}
OTHER_OUTCOME = "Other"
OUTCOME_ORDER = [*TIER3_OUTCOMES.values(), OTHER_OUTCOME]
OUTCOME_COLORS = ["#0ca30c", "#fab219", "#d03b3b", "#8a8a85"]
HOUR_AXIS = alt.Axis(format="%b %d %H:00", labelAngle=0)
PAIRED_COUNT_AXIS = alt.Axis(format="d", tickMinStep=1, minExtent=48)


def hour_scale(since: datetime | None, first: datetime) -> alt.Scale:
    start = utc_hour(since) if since is not None else utc_hour(first)
    end = utc_hour(datetime.now(UTC)) + timedelta(hours=1)
    return alt.Scale(type="utc", domain=[start.isoformat(), end.isoformat()])


def backlog_panel(
    trend: Sequence[BacklogPoint], outcomes: Sequence[Tier3Outcome], since: datetime | None
) -> None:
    st.subheader("Tier 3 backlog")
    st.caption(
        "Items awaiting tier 3 at each worker snapshot, taken once a minute by "
        "default, and below it what the tier-3 passes processed each hour, by how "
        "each item ended. A pass's items count at the UTC hour the pass was "
        "recorded. Over the last seven days the trend shows the last snapshot of "
        "each ten minutes, and over a longer window the last of each hour."
    )
    times = [p.at for p in trend] + [o.hour for o in outcomes]
    if not times:
        st.info(
            "No backlog snapshots and no tier-3 passes recorded in this window. "
            "The worker's backlog snapshot chore writes a snapshot, and the worker "
            "records a pass for each tier-3 chunk while a tier-3 model is configured."
        )
        return
    scale = hour_scale(since, min(times))

    if trend:
        backlog = pd.DataFrame([{"at": p.at, "awaiting": p.awaiting_tier3} for p in trend])
        st.altair_chart(
            alt.Chart(backlog)
            .mark_line(point=_points(len(trend)), strokeWidth=2)
            .encode(
                x=alt.X("at:T", title="snapshot (UTC)", axis=HOUR_AXIS, scale=scale),
                y=alt.Y("awaiting:Q", title="awaiting tier 3", axis=PAIRED_COUNT_AXIS),
                tooltip=[
                    alt.Tooltip(
                        "utcyearmonthdatehoursminutes(at):T",
                        title="snapshot (UTC)",
                        format="%b %d %H:%M",
                    ),
                    alt.Tooltip("awaiting:Q", title="awaiting tier 3"),
                ],
            ),
            width="stretch",
        )
    else:
        st.info(
            "No backlog snapshots in this window. The worker's backlog snapshot "
            "chore writes them; the series cannot be backfilled."
        )

    if outcomes:
        rows = pd.DataFrame(
            [
                {
                    "hour": o.hour,
                    "outcome": TIER3_OUTCOMES.get(o.state, OTHER_OUTCOME),
                    "items": o.items,
                }
                for o in outcomes
            ]
        )
        st.altair_chart(
            alt.Chart(rows)
            .mark_bar()
            .encode(
                x=alt.X(
                    "utcyearmonthdatehours(hour):T", title="hour (UTC)", axis=HOUR_AXIS, scale=scale
                ),
                y=alt.Y("sum(items):Q", title="items processed by tier 3", axis=PAIRED_COUNT_AXIS),
                color=alt.Color(
                    "outcome:N",
                    title=None,
                    sort=OUTCOME_ORDER,
                    scale=alt.Scale(domain=OUTCOME_ORDER, range=OUTCOME_COLORS),
                    legend=alt.Legend(orient="top"),
                ),
                order=alt.Order("outcome_rank:Q"),
                tooltip=[
                    alt.Tooltip(
                        "utcyearmonthdatehours(hour):T", title="hour (UTC)", format="%b %d %H:00"
                    ),
                    alt.Tooltip("outcome:N"),
                    alt.Tooltip("sum(items):Q", title="items"),
                ],
            )
            .transform_calculate(
                outcome_rank=f"indexof({OUTCOME_ORDER!r}, datum.outcome)",
            ),
            width="stretch",
        )
    else:
        st.info(
            "No tier-3 passes recorded in this window. The worker records one for "
            "each tier-3 chunk while a tier-3 model is configured."
        )


def throughput_panel(points: Sequence[ThroughputPoint], since: datetime | None) -> None:
    daily = thinned_backlog(since, datetime.now(UTC))
    unit, step = ("day", timedelta(days=1)) if daily else ("hour", timedelta(hours=1))
    truncate = utc_day if daily else utc_hour
    st.subheader(f"Items finalized per {unit}")
    st.caption(
        f"By the source that decided each item, in UTC {unit}s. An item deferred to "
        f"tier 3 is counted at the {unit} it was deferred, which is when its first "
        "decision was recorded."
    )
    if not points:
        st.info("No finalized items in this window.")
        return
    rows = pd.DataFrame(
        [{"at": truncate(p.hour), "source": p.source, "items": p.items} for p in points]
    )
    end = truncate(datetime.now(UTC)) + step
    start = truncate(since) if since is not None else rows["at"].min()
    time_unit, label = (
        ("utcyearmonthdate", "%b %d") if daily else ("utcyearmonthdatehours", "%b %d %H:00")
    )
    st.altair_chart(
        alt.Chart(rows)
        .mark_bar()
        .encode(
            x=alt.X(
                f"{time_unit}(at):T",
                title=f"{unit} (UTC)",
                axis=alt.Axis(format=label, labelAngle=0),
                scale=alt.Scale(domain=[start.isoformat(), end.isoformat()]),
            ),
            y=alt.Y("sum(items):Q", title="items", axis=COUNT_AXIS),
            color=alt.Color("source:N", title="source"),
            tooltip=[
                alt.Tooltip(f"{time_unit}(at):T", title=f"{unit} (UTC)", format=label),
                alt.Tooltip("source:N"),
                alt.Tooltip("sum(items):Q", title="items"),
            ],
        ),
        width="stretch",
    )
