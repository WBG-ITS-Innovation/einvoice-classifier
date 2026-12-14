from __future__ import annotations

from datetime import UTC, datetime

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.reads import FAILURES_SHOWN, WINDOWS, read_window
from dashboard.timeseries import COUNT_AXIS, backlog_panel, throughput_panel
from einvoice import config
from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.config import redact_secrets
from einvoice.drift import (
    BASELINE_WEEKS,
    DriftReading,
    DriftSettings,
    label,
    read_drift,
    reading,
    resolve_drift,
    status,
)
from einvoice.llm.spend import monthly_cap_from
from einvoice.metrics import CONFIDENCE_BINS, HOURLY_HORIZON, TIER_ORDER

REFRESH_SETTING = "EINVOICE_DASHBOARD_REFRESH_SECONDS"


def _refresh_seconds() -> tuple[float, str | None]:
    raw = config.get(REFRESH_SETTING) or ""
    default = float(config.BY_NAME[REFRESH_SETTING].default or "60")
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return default, f"{REFRESH_SETTING} must be a number of seconds, got {raw!r}"
    if seconds <= 0:
        return default, f"{REFRESH_SETTING} must be greater than 0, got {raw!r}"
    return seconds, None


REFRESH_SECONDS, REFRESH_REFUSAL = _refresh_seconds()


@st.cache_resource
def _metrics() -> PostgresMetricsStore:
    return PostgresMetricsStore(pool(dsn=config.dashboard_dsn(), max_size=2))


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def _read_drift(settings: DriftSettings) -> DriftReading:
    return read_drift(_metrics(), datetime.now(UTC), settings)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def _read(window: str) -> dict:
    return read_window(_metrics(), window, datetime.now(UTC))


def _headline(states: dict[str, int], admission) -> None:
    arrived, cache, awaiting, out_of_scope, failed = st.columns(5)
    arrived.metric("Items arrived", sum(states.values()))
    cache.metric(
        "Cache admission",
        f"{admission.admission_rate:.1%}" if admission.lookups else "no data",
    )
    awaiting.metric("Awaiting tier 3", states.get("AWAITING_TIER3", 0))
    out_of_scope.metric("Out of scope", states.get("OUT_OF_SCOPE", 0))
    failed.metric("Failed", states.get("FAILED", 0))


STATUS_LABELS = {"fired": "Fired", "ok": "Within threshold", "not measured": "Not measured"}


def _drift_panel(settings: DriftSettings | str) -> None:
    st.subheader("Drift signals")
    st.caption(
        f"The last 7 days against the {BASELINE_WEEKS} weeks before, whatever the "
        "window. A fired signal is a prompt to investigate, not a fault: the dashboard "
        "run-book has a playbook for each. A window too small to measure is reported "
        "as such rather than as a signal."
    )
    if isinstance(settings, str):
        st.error(settings)
        return
    try:
        drift = _read_drift(settings)
    except Exception as error:  # noqa: BLE001 - shown on the page rather than ending the dashboard
        st.error(
            "Cannot read the drift signals: " + redact_secrets(config.dashboard_dsn(), str(error))
        )
        return
    signals = drift.signals
    confidence = {
        "this week": drift.current_bins,
        f"previous {BASELINE_WEEKS} weeks": drift.baseline_bins,
    }
    fired = [label(s) for s in signals if s.fired]
    if fired:
        st.warning("Fired: " + ", ".join(fired))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "signal": label(s),
                    "status": STATUS_LABELS[status(s)],
                    "reading": reading(s, settings),
                }
                for s in signals
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    tiers = [
        t for t in TIER_ORDER if any(b.tier == t for bins in confidence.values() for b in bins)
    ]
    if not tiers:
        st.info("No tier predictions in the last five weeks.")
        return
    st.caption("Each tier's top confidence, as a share of that tier's predictions in each window.")
    order = list(confidence)
    labels = [f"{b / CONFIDENCE_BINS:.1f}" for b in range(CONFIDENCE_BINS)]
    for tier, column in zip(tiers, st.columns(len(tiers))):
        rows = []
        for window, bins in confidence.items():
            mine = [b for b in bins if b.tier == tier]
            total = sum(b.items for b in mine)
            rows += [
                {"window": window, "from": labels[b.bin], "share": b.items / total} for b in mine
            ]
        column.altair_chart(
            alt.Chart(pd.DataFrame(rows), title=tier.replace("tier", "Tier "))
            .mark_bar()
            .encode(
                x=alt.X(
                    "from:O",
                    title="top confidence, from",
                    sort=labels,
                    scale=alt.Scale(domain=labels),
                    axis=alt.Axis(labelAngle=0),
                ),
                xOffset=alt.XOffset("window:N", sort=order),
                y=alt.Y("share:Q", title="share of predictions", axis=alt.Axis(format="%")),
                color=alt.Color(
                    "window:N", sort=order, title=None, legend=alt.Legend(orient="top")
                ),
                tooltip=["window:N", "from:O", alt.Tooltip("share:Q", format=".1%")],
            ),
            width="stretch",
        )


def _funnel_panel(funnel) -> None:
    st.subheader("Where items ended up")
    st.caption(
        "Share of items that reached a source. Deferred and failed items have "
        "none, so they are counted under states rather than here."
    )
    if not funnel:
        st.info("No finished items in this window.")
        return
    rows = pd.DataFrame([{"source": r.source, "items": r.items, "share": r.share} for r in funnel])
    st.bar_chart(rows.set_index("source")[["items"]])
    st.dataframe(
        rows.assign(share=rows["share"].map("{:.1%}".format)),
        hide_index=True,
    )


def _escalation_panel(escalation) -> None:
    st.subheader("Escalation by tier")
    st.caption(
        "Escalation is counted where the tier decided: each prediction row a tier "
        "wrote counts as reached, whether or not its answer won, and as escalated "
        "when that tier passed the item on. An item deferred to tier 3, failed or "
        "left at low confidence counts its tiers as escalated, and a retry counts again."
    )
    if not escalation:
        st.info("No tier predictions recorded in this window.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "tier": r.tier,
                    "reached": r.reached,
                    "escalated": r.escalated,
                    "rate": f"{r.rate:.1%}",
                }
                for r in escalation
            ]
        ),
        hide_index=True,
    )


def _band_panel(bands) -> None:
    st.subheader("Outcomes by threshold band")
    st.caption(
        "The band a line's monetary value resolved to, against how the item "
        "ended. This is what the value-band thresholds steer."
    )
    if not bands:
        st.info("No banded items in this window.")
        return
    st.dataframe(
        pd.DataFrame([{"band": r.band_id, "state": r.state, "items": r.items} for r in bands])
        .pivot(index="band", columns="state", values="items")
        .fillna(0)
        .astype(int)
    )


def _cache_panel(admission) -> None:
    st.subheader("Cache admission")
    if admission.lookups == 0:
        st.info("No cache lookups recorded in this window.")
        return
    st.write(
        f"{admission.lookups} lookups, {admission.hits} hits, "
        f"{admission.admitted} admitted ({admission.admission_rate:.1%}). "
        f"Rejected: {admission.rejected_weak} too weak for the band, "
        f"{admission.rejected_context} on context."
    )


CATEGORIES_SHOWN = 15
COMPONENT_LABELS = {
    "tier1": "Tier 1",
    "tier2": "Tier 2",
    "tier3": "Tier 3",
    "intake_rule": "Intake rules",
}


def _when(at: datetime | None) -> str:
    return "" if at is None else at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _category_panel(weeks) -> None:
    st.subheader("Categories this week and last")
    st.caption(
        "Items finalized with a category in the last seven days, beside the seven "
        f"before. A reviewed item counts under the reviewer's category. The "
        f"{CATEGORIES_SHOWN} largest this week are charted; the table has every one."
    )
    if not weeks:
        st.info("No categorized items in the last two weeks.")
        return
    rows = pd.DataFrame(
        [
            {"category": w.category, "this week": w.this_week, "previous week": w.previous_week}
            for w in weeks
        ]
    )
    charted = rows.head(CATEGORIES_SHOWN)
    weeks_order = ["this week", "previous week"]
    st.altair_chart(
        alt.Chart(charted.melt("category", var_name="week", value_name="items"))
        .mark_bar()
        .encode(
            y=alt.Y(
                "category:N",
                sort=list(charted["category"]),
                title=None,
                axis=alt.Axis(labelLimit=360),
            ),
            yOffset=alt.YOffset("week:N", sort=weeks_order),
            x=alt.X("items:Q", title="items", axis=COUNT_AXIS),
            color=alt.Color(
                "week:N", sort=weeks_order, title=None, legend=alt.Legend(orient="top")
            ),
            tooltip=["category:N", "week:N", "items:Q"],
        ),
        width="stretch",
    )
    st.dataframe(rows, hide_index=True)


def _model_versions_panel(versions) -> None:
    st.subheader("Model versions in use")
    st.caption(
        "The versions the pipeline stamped on items it finished in this window, "
        "not the ones the configuration names. An answer served from the cache "
        "carries the version that computed it. Two versions of one tier mean a "
        "swap inside the window; a tier with no row finished nothing in it."
    )
    if not versions:
        st.info("No finished items in this window.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "component": COMPONENT_LABELS.get(v.component, v.component),
                    "version": v.version,
                    "items": v.items,
                    "last seen": _when(v.last_seen),
                }
                for v in versions
            ]
        ),
        hide_index=True,
    )


def _failures_panel(failures) -> None:
    st.subheader("Recent failures")
    st.caption(
        f"The {FAILURES_SHOWN} most recent failed items, whatever the window. "
        "Descriptions are taxpayer data."
    )
    if not failures:
        st.info("No failed items.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "when": _when(f.finalized_at or f.arrived_at),
                    "invoice": f.invoice_id,
                    "line": f.line_no,
                    "description": f.description,
                    "error": f.error or "retries exhausted by the janitor",
                }
                for f in failures
            ]
        ),
        hide_index=True,
    )


def _reviews_panel(reviews) -> None:
    st.subheader("Human review")
    st.caption(
        "Reviews recorded in this window, and how many of those `review harvest` "
        "has already copied into the training corpus. A line a reviewer ruled out "
        "of scope counts as reviewed and is never copied."
    )
    reviewed, harvested = st.columns(2)
    reviewed.metric("Items reviewed", reviews.reviewed)
    harvested.metric("Already in the training corpus", reviews.harvested)


def _spend_panel(spend, period: str, cap: float | None, refusal: str | None) -> None:
    if spend is None:
        return
    st.subheader("Tier 3 spend")
    st.caption(
        f"The LLM tier's spend in {period}, the current UTC month, whatever the window. "
        "Reserved is money held for calls still in flight."
    )
    if refusal:
        st.error(refusal)
    spend = spend.with_cap(cap)
    spent, reserved, cap_metric = st.columns(3)
    spent.metric("Spent (USD)", f"{spend.spent_usd:.2f}")
    reserved.metric("Reserved (USD)", f"{spend.reserved_usd:.2f}")
    cap_metric.metric(
        "Monthly cap (USD)",
        "not set" if spend.cap_usd is None else f"{spend.cap_usd:.2f}",
        None if spend.remaining_usd is None else f"{spend.remaining_usd:.2f} left",
        delta_color="off",
    )


@st.fragment(run_every=REFRESH_SECONDS)
def _rerun_when_due() -> None:
    if st.session_state.get("rendered", False):
        st.session_state["rendered"] = False
        return
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="e-invoice classification", layout="wide")
    st.title("E-invoice item classification")
    st.caption(
        "This page has no access control. It is bound to the loopback interface; "
        "adding authentication belongs with whoever exposes it."
    )

    st.session_state["rendered"] = True
    _rerun_when_due()
    window = st.sidebar.selectbox("Window", list(WINDOWS))
    drift: DriftSettings | str
    try:
        drift = resolve_drift()
    except ValueError as error:
        drift = str(error)

    try:
        read = _read(window)
    except Exception as error:  # noqa: BLE001 - shown on the page rather than ending the dashboard
        st.error(
            "Cannot read the pipeline database: "
            + redact_secrets(config.dashboard_dsn(), str(error))
        )
        st.stop()

    st.sidebar.caption(
        f"Read at {_when(read['at'])}. The page reads again and redraws itself every "
        f"{REFRESH_SECONDS:g} seconds."
    )
    st.sidebar.caption(
        "Counted windows start on the UTC hour, or on the UTC day for anything more "
        f"than {HOURLY_HORIZON.days} days old, and run to the end of the current hour."
    )
    if REFRESH_REFUSAL is not None:
        st.sidebar.error(REFRESH_REFUSAL)
    _headline(read["states"], read["admission"])
    _drift_panel(drift)
    throughput_panel(read["throughput"], read["since"])
    _funnel_panel(read["funnel"])
    _escalation_panel(read["escalation"])
    _band_panel(read["bands"])
    _cache_panel(read["admission"])
    backlog_panel(read["trend"], read["outcomes"], read["since"])
    _category_panel(read["weeks"])
    _model_versions_panel(read["versions"])
    _reviews_panel(read["reviews"])
    try:
        cap, cap_refusal = monthly_cap_from(), None
    except ValueError as error:
        cap, cap_refusal = None, str(error)
    _spend_panel(read["spend"], read["spend_period"], cap, cap_refusal)
    _failures_panel(read["failures"])


if __name__ == "__main__":
    main()
