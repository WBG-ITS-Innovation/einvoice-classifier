# Operational Dashboard Run-Book

Covers running the operational dashboard: building and starting the `einvoice-dashboard` image, the access control it does not have and the three things that bound that, pointing it at a read-only database role, what each panel reads, and what the page still does not show.

The dashboard is a view. Every number on it comes from the same `MetricsStore` port `einvoice report` reads, so anything the page shows can also be printed in a terminal - see "The Same Numbers Without a Browser" below.

---

## Read This First: The Page Has No Access Control

The dashboard ships without authentication, by decision.
Whoever deploys it fronts it with the access control they already run; an identity layer built against an environment this project does not know is one the operator would have to remove.

The panels show item descriptions and error messages, which are taxpayer data.
Three things bound the exposure, and **none of them may be relaxed without putting authentication in front of the page first**:

1. **A Compose profile.** The service is behind `--profile dashboard`, so `docker compose up` never starts it and no restart policy revives it after a host reboot. Bringing it up is an explicit act.
2. **A loopback-only port.** The published port is `127.0.0.1:8501:8501`, so the page is reachable from the host and from nowhere else.
3. **A read-only database role.** `002_readonly_role.sql` creates `einvoice_readonly`, which holds `USAGE` on the schema and `SELECT` on its tables and nothing else. As shipped the dashboard service reads `EINVOICE_DSN` from `.env`, which is the pipeline's read-write role - attaching a login role to `einvoice_readonly` and pointing the dashboard at it is the operator step in "Connect Through the Read-Only Role" below.

---

## Prerequisites

- The Compose stack up and migrated, per `container-deployment.md`. The dashboard reads the same database; it creates nothing and migrates nothing.
- `.env` present beside `compose.yaml`, with `EINVOICE_DSN` set. The dashboard service reads that file, and the page cannot start without a DSN. It reads `EINVOICE_DASHBOARD_DSN` instead when that is set, which is how it reads from a replica ("Reading From a Replica" below).

---

## Connect Through the Read-Only Role

Do this before the first start.
Started first, the page runs on the pipeline's read-write DSN, and only recreating the container changes that.

The password you generate here is used twice, in the role and in the DSN below, and the two must stay in step the way `POSTGRES_PASSWORD` and `EINVOICE_DSN` do in `.env`.

`einvoice_readonly` is created `NOLOGIN`: it grants no way in by itself, which keeps credential handling with whoever owns the deployment.
Create a login role that inherits it:

```bash
docker compose exec postgres psql -U einvoice -d einvoice \
  -c "CREATE ROLE dashboard LOGIN PASSWORD '<a password you generated>'; GRANT einvoice_readonly TO dashboard;"
```

```
CREATE ROLE
GRANT ROLE
```

Then override the DSN for the dashboard service only.

**Do not edit `compose.yaml` to do it.**
That file is tracked in git and the change carries a database password, so an edit there is one `git commit -a` away from publishing it.
Create a local override file beside it instead, which compose reads automatically:

```bash
cat > compose.override.yaml <<'YAML'
services:
  dashboard:
    environment:
      EINVOICE_DSN: postgresql://dashboard:<the password>@postgres:5432/einvoice
YAML
```

That is the whole file.
An override merges into the service `compose.yaml` already defines, so it needs only the keys it changes: the `build`, `image`, `env_file`, `networks`, `ports`, `depends_on` and `profiles` the real service carries all come from `compose.yaml` untouched.
A service's `environment` entry wins over the same variable in its `env_file`, which is what makes this an override rather than a conflict.

`.gitignore` excludes `compose.override.yaml` and the three other spellings compose auto-loads (`compose.override.yml`, `docker-compose.override.yaml`, `docker-compose.override.yml`), alongside `.env` and for the same reason.
Delete the file when the page no longer needs it - see "Stop It" below.

The container started in "Start It" below reads this DSN from its first start; if a dashboard container is already running, recreate it with `docker compose --profile dashboard up -d`, since an environment change does not reach a running container.

Verify the role cannot write:

```bash
docker compose exec postgres psql -U einvoice -d einvoice \
  -c "BEGIN; SET ROLE einvoice_readonly; DELETE FROM invoice_items; ROLLBACK;"
```

```
BEGIN
SET
ERROR:  permission denied for table invoice_items
```

The refusal is the whole result; the explicit transaction means nothing could have been deleted even if it had not refused.

**A later migration must be applied by the same role that ran `002_readonly_role.sql`.**
Postgres records default privileges per granting role, so a table created by a different role is invisible to `einvoice_readonly`, and the affected panel then shows nothing rather than failing.
Run `docker compose run --rm einvoice migrate` as the role that ran the first migration, or re-run the `GRANT SELECT ON ALL TABLES` afterwards.

---

## Reading From a Replica

The page only reads, so it can read from a physical streaming replica of the pipeline database instead of from the primary the worker writes to, which takes its queries off the primary.
It needs nothing changed in the database: a physical replica carries every table, function and index the page reads, including the metric rollup, and the triggers and the worker's `metrics fold` that keep the rollup current run on the primary and replicate like any other write.
A fold is one transaction, so the page sees it whole or not at all.
A logical replica is the harder fit and is not covered here: it would need the migrations applied on the subscriber, every table the page reads published, and the triggers left inactive there.

**Point the page at the replica with `EINVOICE_DASHBOARD_DSN`.**
The page connects to `EINVOICE_DASHBOARD_DSN` when it is set and to `EINVOICE_DSN` when it is not; nothing else reads it, so the worker and every command keep the primary.
It is a secret like `EINVOICE_DSN`: `einvoice config show` masks its password, and the page scrubs it out of any error it shows.
Put it in `.env`, or ask `einvoice setup` to (below):

```
EINVOICE_DASHBOARD_DSN=postgresql://dashboard:<the password>@<replica host>:5432/einvoice
```

Recreate the page's container for it to take effect: `docker compose --profile dashboard up -d dashboard`.
It takes precedence over the `EINVOICE_DSN` that the `compose.override.yaml` above gives the page, which can stay: the page reads `EINVOICE_DASHBOARD_DSN` first whatever else names a database.
Removing the override's `environment` entry for the dashboard is optional tidying; keep the file itself, since it may also carry the stack's project, volume and network names, and a stack started without them can bring Postgres up on an empty volume.

**Connect as the read-only `dashboard` role.**
Create it on the primary as "Connect Through the Read-Only Role" shows; roles belong to the whole cluster and replicate with it, so the role and its password exist on the replica too, and a standby refuses writes in any case.
`pg_hba.conf` on the replica must let `dashboard` connect from the page's host, which is a separate file from the primary's.

**On the replica, set `hot_standby_feedback = on`.**
The worker's fold empties `metric_deltas` every minute, and vacuum on the primary then removes rows a page query on the replica may still be reading.
Without feedback the replica cancels that query with a recovery conflict (`canceling statement due to conflict with recovery`), and the page shows it as a read error until its next refresh.
With feedback the replica tells the primary which rows it still needs, at the cost of the primary keeping those rows a little longer.
Raising `max_standby_streaming_delay` instead lets the replica pause applying changes until the query ends, which trades the cancelled read for a replica that falls further behind; feedback is the better fit for short reads like the page's.

```bash
psql -h <replica host> -U postgres -c "ALTER SYSTEM SET hot_standby_feedback = on;" -c "SELECT pg_reload_conf();"
```

**Expect the figures to trail the primary by the replica's lag.**
The page's windows are measured from its own clock, so while the replica catches up, the most recent minutes can read low and a just-finished item may still show as in flight.
On the primary, `SELECT application_name, replay_lag FROM pg_stat_replication;` shows how far behind each replica is.

**`einvoice setup` asks for it.**
After the database it asks for the page's connection string, optional, with Enter keeping what the file holds and `none` clearing it.
It connects from the host and says whether the server is a standby (`pg_is_in_recovery()`), or warns that it is a primary, in which case the page's reads still land on a server that takes writes.
In an answers file the keys are `dashboard_dsn` and `dashboard_unreachable` (`keep` a connection string the host cannot reach, such as one only the container's network resolves).

**The same figures from the command line read the replica with `--dsn`:**

```bash
python -m einvoice report --dsn postgresql://dashboard:...@<replica host>:5432/einvoice --since-hours 24
```

A standby refuses the `command_runs` row `report` writes for every run, so it prints `warning: command auditing skipped` and reports anyway; that run is then missing from the audit, which is why the worker's own commands always name the primary.

---

## Start It

```bash
docker compose --profile dashboard up -d --build
```

`--build` on the first run: the `dashboard` service is the only one built from `Dockerfile.dashboard`, and a bare `docker compose build` with no profile named would not reach it - `worker` is the only service that build would touch, since it is the one buildable service with no profile of its own (see `container-deployment.md`).

`docker compose --profile dashboard ps` then lists `dashboard` beside `postgres` and `worker`, with the port `127.0.0.1:8501->8501/tcp`.

Confirm the override reached the container, password masked on the way out:

```bash
docker compose exec dashboard sh -c 'echo "$EINVOICE_DSN" | sed "s#://\([^:]*\):[^@]*@#://\1:***@#"'
```

```
postgresql://dashboard:***@postgres:5432/einvoice
```

The user must read `dashboard`, not `einvoice`.

Then open `http://127.0.0.1:8501` **on the host**.
From a terminal, `curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8501` prints `200` once the page is serving; the panels themselves render over a websocket, so a terminal cannot show them.

To check the page's numbers without a browser, read through the same role it connects as:

```bash
docker compose exec postgres psql -U einvoice -d einvoice \
  -c "SET ROLE einvoice_readonly; SELECT state, count(*) FROM invoice_items GROUP BY 1 ORDER BY 1;"
```

These counts match the headline state counts for "All time", and the `by state` block of `einvoice report`.

### Reaching it from a workstation

Do not republish the port.
Forward it over SSH instead, which keeps the page off the network and leaves the authentication question with a system that already answers it:

```bash
ssh -L 8501:127.0.0.1:8501 operator@pilot-host
```

Changing the mapping in `compose.yaml` to `8501:8501` publishes the page on every interface the host has, with no login, showing taxpayer data.
That edit belongs in the same change as an authenticating proxy in front of it, never on its own.

### Stop It

Stop the page and leave the rest of the stack running:

```bash
docker compose --profile dashboard stop dashboard
```

`docker compose down` takes the whole stack down instead, the Postgres container included, which is not what stopping a read-only page calls for.

Then remove the override, so no file on disk carries the dashboard's password longer than the page needed it:

```bash
rm compose.override.yaml
```

---

## What Each Panel Reads

Every panel goes through `MetricsStore`, and the sidebar window - last 24 hours, last 7 days, or all time - is passed to each method as a lower bound.
The page keeps a reading for `EINVOICE_DASHBOARD_REFRESH_SECONDS` (60 by default) per window, then reads again, and an open page redraws itself at that same interval; the sidebar says when it last read.
A widget change within that interval reruns no query.
The counted panels read `metric_rollup`, the hourly totals triggers keep current (migration 012), so no panel scans `invoice_items` or `predictions_log` whatever the window: at 2M items the page's every read, all three windows and the drift signals, takes about 1.6 seconds, against 6.3 before the rollup.
**Counted windows start on the hour.** A window starts at the start of the UTC hour holding its lower bound, or of the UTC day for a bound more than 30 days old, where the rollup keeps days, and runs to the end of the current hour; the sidebar says so.
The window filters a different clock per panel, because an item's arrival, a prediction's production and an audit entry's occurrence are three different times:

| Panel | Reads | Window filters on |
|---|---|---|
| Headline numbers | items by state from the rollup, the in-flight ones counted live, plus the cache counters | the item's arrival, and the classify run's own time for the cache figure |
| Drift signals | the rollup's accepted categories by `finalized_at`, and each tier's top confidence and tier-1 escalation by `produced_at` | not the window: always the seven days before now against the four weeks before that |
| Where items ended up | `invoice_items` grouped by `final_source` | the item's arrival |
| Escalation by tier | the rollup's `predictions_log` rows per tier, and whether each passed its item on | the prediction's own timestamp |
| Outcomes by threshold band | `invoice_items` grouped by band and state | the item's arrival |
| Cache admission | the cache counters in `audit_entries` where `kind = 'classify_run'` | when the run was recorded |
| Tier 3 backlog | `audit_entries` where `kind = 'backlog_snapshot'` for the depth, the last of each hour over a window longer than seven days, and the `by_state` counts where `kind = 'tier3_run'` for what each pass processed, per UTC hour | when the snapshot or the pass was recorded |
| Items finalized per hour, or per day over a window longer than seven days | the rollup's items by UTC hour of `finalized_at` and by `final_source` | the item's `finalized_at` |
| Categories this week and last | `invoice_items`, the reviewer's category where there is one | not the window: always the seven days before now and the seven before that |
| Model versions in use | the tier and intake-rule version columns on `invoice_items` | the item's `finalized_at` |
| Human review | `invoice_items.reviewed_at`, and whether `reviewed_examples` holds the item | the review's own time |
| Recent failures | the twenty newest `FAILED` items | not the window |

Readings that look like defects and are not:

- **The funnel's items and the state counts do not add up to the same total.** An item deferred to tier 3 and an item that failed have no `final_source`, so neither appears in the funnel. The state counts are what account for every item.
- **Escalation is counted where the tier decided.** Every prediction row a tier wrote counts as reached, whether or not its answer won, and as escalated when the result it was written with ended at another source: an item deferred to tier 3, failed or left at low confidence counts its tiers as escalated, and a retry counts again. A tier-1 deferral in one week stays in that week's escalations when tier 3 answers it the next.
- **An item deferred to tier 3 is counted in the hour it was deferred**, because `finalized_at` records an item's first decision, not its last.
- **Model versions count answers served from the cache** under the version that computed them, and show what ran rather than what `.env` names: a worker not recreated after a model swap keeps reporting the old version, which is the point.
- **A failure with no error message is one the janitor gave up on** after the item's retries ran out. It is dated by its arrival, unless it had been deferred to tier 3 first, in which case it carries that deferral's `finalized_at` and is dated by that.
- **The backlog series is only as dense as the worker's `backlog snapshot` chore, and has gaps wherever the worker did not run.** It cannot be backfilled: an item leaves `AWAITING_TIER3` as soon as tier 3 processes it, so only a reading taken at the time records how deep the queue was. The chore runs every `EINVOICE_WORKER_SNAPSHOT_EVERY` seconds (60 by default), so the panel lags a live count by up to that.
- **A tier-3 pass's items all count at the hour the pass was recorded**, not when each item finished, because the pass records one set of counts when its chunk ends.
  A chunk takes minutes, so an item can land in the next hour's bar; an hour with no bar is an hour no tier-3 chunk ran, which with a growing backlog is the thing to look at.
  Low confidence is what tier 3 could not decide either, so those items wait for a reviewer.

`0.0%` and "no data" are different: a cache admission rate of zero means every lookup was refused, and no lookups at all means no classify run happened in the window. Each panel says which it is rather than rendering a zero for both.

---

## What the Page Still Does Not Show

Every panel the design lists renders.
The tier-3 pass results appear only when tier 3 runs: inside the worker's round-robin loop whenever `EINVOICE_TIER3_MODEL` names a model or the LLM tier is configured (see "What the Worker Does" in `container-deployment.md`), and by hand with `einvoice tier3 run`; without either no pass is recorded.

---

## When a Drift Signal Fires

Each signal compares the last seven days with the four weeks before them.
A fired signal says the traffic or the models changed, not that something is broken, and nothing alerts on it: someone reads the page or the report.
"Not measured" means a window held fewer than `EINVOICE_DRIFT_MIN_ITEMS` items (5,000 by default), and is not a reading at all.
The baseline reaches back 35 days, so a retention window shorter than that - `EINVOICE_RETENTION_DONE_DAYS` is the one that matters - deletes part of it, and the states kept longer then outweigh the rest; keep every item window at 35 days or more.
Lowering that floor to make a signal appear on a quiet deployment trades it for noise: at 200 items this week against 800 before, an unchanged category mix already diverges by about 0.09.

The thresholds are in `.env` and are read by both the page and `einvoice report`:

| Variable | Default | Fires when |
|---|---|---|
| `EINVOICE_DRIFT_CATEGORY_DIVERGENCE` | 0.05 | the category mix diverges at least this far (Jensen-Shannon, base 2, from 0 to 1) |
| `EINVOICE_DRIFT_CONFIDENCE_DROP` | 0.05 | a tier's mean top confidence falls by at least this much |
| `EINVOICE_DRIFT_ESCALATION_RISE` | 0.05 | the tier-1 escalation rate rises by at least this much (0.05 is five percentage points) |
| `EINVOICE_DRIFT_MIN_ITEMS` | 5000 | - (the sample each window needs before any of the three is measured) |

An out-of-range value is refused: the page shows the refusal in place of the drift panel, and `einvoice report` exits before it connects.

### Category mix

The share of items in each category the pipeline accepted has moved.
A reviewer's correction does not count here, so a burst of reviews cannot fire it.
Nor does an item tier 3 decided: its decision is dated from when it was deferred, so a tier-3 backlog would otherwise thin the current week's share of exactly the categories tier 3 resolves and read as a shift.

1. Open "Categories this week and last" for a first look at which categories moved. It is not the signal's own reading: it counts the reviewer's category where there is one and compares one week rather than four, so a category that moved there and not in the signal moved through reviews.
2. A category that grew with real traffic behind it - a holiday, a new large filer, a sector change - is the world moving, and needs nothing.
3. A category that grew while "Model versions in use" shows a new version inside the window points at the swap: compare that version's answers on a sample of the grown category's items with the previous version's.
4. A category that appeared or vanished after a taxonomy promotion is the promotion, and the signal settles five weeks later, once the baseline holds only the new taxonomy.
5. If the mix moved and none of the above explains it, sample items from the grown category for review: the descriptions may be a new kind of line the models were not trained on, which is what retraining is for.

### Tier confidence

The tier's mean top confidence fell: it is less sure of its answers than it was.
The chart under the table shows where the mass moved.

1. Check "Model versions in use" first. A new version inside the window explains a shift on its own; compare the two versions' `tier2 evaluate` or `tier3 evaluate` reports, or tier 1's coverage curve, before deciding whether the new one is worse or only differently calibrated.
2. Check "Outcomes by threshold band": more `LOW_CONFIDENCE` items in one band means the drop is costing reviews there.
3. With no swap, the input changed. Sample the tier's lowest-confidence predictions from this week and read the descriptions: new suppliers, a new product line, or a different description style all lower confidence before they change the category mix.
4. A tier whose confidence fell while its accepted categories stayed right on review is under-confident rather than wrong, which is a calibration matter for that tier's next build.

### Tier-1 escalation

A larger share of items reaching tier 1 went on to tier 2 or tier 3.
That costs throughput, and sustained, it grows the tier-3 backlog.
An item still awaiting tier 3 counts as escalated by its current state, so on a deployment running without tier 2 a growing backlog nudges this week's rate up by itself.

1. Read it beside the tier-1 confidence signal: escalation rising with confidence falling is the same input change seen twice, and the steps above apply.
2. Escalation rising with tier-1 confidence steady points at the thresholds rather than the model. Check whether a threshold policy was promoted inside the window, which `reference_changes` records.
3. Check "Tier 3 backlog": if the backlog is growing too, the responses in rising order of cost are to widen the low-value bands, tune the tier-3 chunk size, add tier-3 replicas, or give tier 3 its own compute.

---

## The Same Numbers Without a Browser

```bash
docker compose run --rm einvoice report --since-hours 24
```

Or, with a virtual environment active on a host that can reach the database:

```bash
python -m einvoice report --dsn postgresql://... --since-hours 24
```

Omit `--since-hours` for all of recorded history.
The report and the page read the same store through the same port, so a number that differs between them is a rendering defect in one of them and worth reporting rather than reconciling by hand.

`report` writes a `command_runs` row like every other command; opening the dashboard does not.

---

## Troubleshooting

**"Cannot read the pipeline database".**
The page shows this instead of a traceback, with the DSN's password scrubbed out of the message.
Check `EINVOICE_DSN` for the dashboard service, that the `postgres` service is healthy, and that migrations have been applied.
A stale `einvoice_pgdata` volume keeps the password it was initialized with and ignores a new `POSTGRES_PASSWORD`.
The page names the database's own authentication refusal rather than timing out - see the same note in `container-deployment.md`.

**A panel is empty where the report shows rows.**
Check the window: the page defaults to a bounded one, and the report defaults to all of history.

**Every panel is empty on a fresh install.**
Expected until the worker's `ingest` and `classify` jobs have run at least once - which happens automatically once the stack is up and a row lands in `invoice_landing`, per `container-deployment.md`.
That populates the funnel, the states and the cache counters; the backlog series starts with the worker's first `backlog snapshot`.

**A panel is empty after a new migration.**
The read-only role may not be able to see the new table - see the grantor note in "Connect Through the Read-Only Role".

**The startup log advertises an External URL.**
Streamlit prints `Local`, `Network` and `External` URLs describing the inside of the container, where it binds `0.0.0.0:8501`.
Only `127.0.0.1:8501` on the host is published, so the network and external URLs are not reachable and are not a sign that the page is exposed.

**The page is slow to first render.**
It opens its own connection pool on first load and holds at most two connections for the life of the process. Streamlit re-executes the page file on every interaction, so that pool is cached deliberately; restarting the container is what releases it.
