# Performance and scaling: where the time goes, and what to change

This is an analysis, measured in December 2026 on a full replay of 15.25M invoice lines, of where the pipeline spends its time, what limits it, how it would behave at 10x and 100x the data, and how the dashboard would run against a read replica.
It proposes changes ranked by gain against effort; none of them was built when it was written.
Five have been built since, and [What was built, and what it measured](#what-was-built-and-what-it-measured) at the end records each one's effect; the analysis above that section is kept as it was measured, as the "before".

## The short answer

The tier-1 model is not slow, and Postgres is not undersized for its work: the pipeline is slow because of how it talks to Postgres.
Bare tier-1 inference classifies 15,472 items per second on one thread; the `classify` job around it classified 68 per second on the same items, and 97% of that job's time was spent waiting on the database.
Postgres itself did under 1 ms of work per item; the rest was round trips, one transaction per item and about two commits per item, each waiting for the write-ahead log to reach disk.
The same SQL issued once per 1,000-item chunk instead of once per item ran at 4,661 items per second under the same load, about 50 times faster.
A second, separate defect made classify slower the longer it ran: the claim that picks the next chunk walked every already-classified row first, so a chunk took 0.89 s at the start of the live replay and 4.43 s at its end.
Tier 3 is a different case: it is bound by the model, and on this machine by the model running inside Docker on macOS, which hides the CPU's matrix instructions from the container.
The Postgres server runs on its stock settings, which cost a further 30-50% and are a configuration change, not new hardware.

So the answer to "upgrade or infrastructure" is: mostly neither.
The largest gains are two design changes inside the code (set-based writes per chunk, and an exact index for the classify claim), then Postgres configuration, and only then hardware.

## How this was measured

Two sources, kept apart below.
The live replay stack: 15.25M lines through `ingest`, `classify` (tier 1, tier 2 disabled), `tier3 run` (a DistilBERT model exported to ONNX) and `output`, on one Mac with 12 cores and 24 GB, Docker Desktop's virtual machine given 7.75 GB, and Postgres 17 in a container on its stock configuration.
It was read only: `command_runs`, `audit_entries`, `pg_stat_*` views, `EXPLAIN` and container statistics, without changing anything on it.
A scratch Postgres 17 container on the same machine, loaded with a seeded uniform sample of 200,000 real lines (and with up to 8.2M rows of history for the scaling points), running the pipeline's own jobs with the deployed tier-1 bundle and tier-3 model, profiled with `cProfile`, timing around every database call, and `pg_stat_statements`.
The live worker was using 500-1,200% CPU during the scratch runs, so the scratch figures are low in absolute terms (a `SELECT 1` took 0.7-1.4 ms); the shape of each measurement, how many statements and commits per item and which share goes where, does not depend on that load.
Where an absolute rate matters, the live replay's own rates are quoted.

## Where the time goes, stage by stage

| Stage | Live replay | Scratch, per item | Share of the stage's time |
|---|---|---|---|
| ingest | 30,509 chunks in 1.1 h | 7,200-9,800 items/s, flat from 0.2M to 8.2M rows | already one statement per chunk |
| classify | 15,255 chunks of 1,000 in 11.0 h, about 385 items/s on average; a chunk took 0.89 s in the first hour and 4.43 s in the last | 68 items/s; bare tier 1 on the same items 15,472 items/s | database 97.1%, model 1.5%, Python 1.2% |
| tier 3 | 59,000 items in 10 minutes after the fixes, about 354,000 per hour, 9.7 ms per item at chunk 200, worker at about 1,200% CPU, Postgres at 1-30% | 48-50 items/s inside the deployed image (half model, half database); 59-73 items/s on the host (85-89% database) | model-bound on the live stack |
| output | 0.02-0.04 s per batch since the export fix | 8,600-10,700 items/s, flat to 8.2M rows | already one statement per batch |

### Classify: one transaction per item

`classify_once` claims a chunk of 1,000 items in one statement, but then, for each item, looks it up in the cache, writes its result (an `UPDATE` of `invoice_items` and an `INSERT` into `predictions_log`) and, when tier 1 accepts it, writes a cache entry, each through its own transaction.
Measured with `pg_stat_statements`: 6.1-7.1 statements and 1.85-2.0 commits per item.
In the 200,000-item run the commits alone took 1,682 s of client time (369,778 of them), the statements 748 s and the `BEGIN`s 418 s, against 43 s of model time.
`cProfile` puts 85% of the job in psycopg waiting on its socket.
On the server side the same work costs 0.3-0.9 ms per item; the client waits 7-15 ms for it, because every commit waits for its write-ahead log flush and every statement is a round trip.
The same statements in set form, one `UPDATE ... FROM unnest(...)` and one `INSERT ... SELECT FROM unnest(...)` per chunk inside one transaction, ran at 4,661 items per second against 94 for the current path in the same conditions (a what-if script, not the product code).
Two workers side by side ran 2.0-2.7 times as fast as one, which is the signature of a latency limit rather than a database at capacity: the server has idle time while each worker waits.

Tier 1 has its own fixed cost: about 18 ms per `predict_proba` call, from three calibration folds of 80 one-vs-rest models, whatever the batch size.
The cascade already calls it once per chunk, so it is 1.5% of classify; it is why bare tier 1 at one item per call runs at 64 items per second, and why batching it was right.

### Classify: a claim that slows as it runs

The classify claim is `state = 'PENDING' ORDER BY arrived_at LIMIT 1000`.
With millions of items pending, the planner walks `idx_items_arrived_at` from the oldest row and filters by state, so it reads past every item already classified before it reaches a pending one.
On the scratch database that read 2,000,000 rows to return 1,000 at 2.2M rows of history (426 ms), and 8,000,000 at 8.2M (7.9 s, 1.6M buffers).
A partial index `(arrived_at) WHERE state = 'PENDING'`, created on the scratch copy only, returned the same chunk in 0.97 ms.
The live replay shows the same curve: its classify chunks took 0.89 s in the first hour, 2.24 s at 02:00, 3.24 s at 06:00 and 4.43 s at the end, five times slower by the end of a run whose per-item work did not change.
Today the live database has nothing pending, so the planner reads `idx_items_state` instead and the claim takes 0.03 ms; the defect returns with the next large batch.
It is the same flaw migration 011 fixed for the export read: an index that holds every row when the query only wants the rows still owed work.

### Tier 3: the model, and Docker on macOS

The tier-3 model runs at 479-500 items per second natively on the Mac's CPU, but at 54 per second inside the deployed image with onnxruntime's default thread count, and 105 per second with four threads.
Docker Desktop's virtual machine does not expose the CPU's matrix extension (SME) to the container: a float32 matrix multiply ran at 65 GFLOPS inside the container against 1,540 on the host.
A production server with an x86 CPU and no virtual machine between the model and the hardware would not pay this penalty, but would still need the thread count set: four threads gave the same pipeline throughput as the default with 41% of the CPU.
The live stack confirms the model is the limit now: since the export fix and the dashboard fix the worker uses all twelve cores while Postgres sits at 1-30%, and a 200-item chunk takes 1.95 s, of which exporting its results takes 0.02 s.

### The metric triggers

The triggers migration 012 added, which keep the dashboard's rollup current, roughly double Postgres's own work per item.
They cost 0-25% of throughput on today's per-item path, where waiting dominates, and 36% of the time in the set-based what-if, where the database work is all that is left.
That cost buys a dashboard that answers in 0.2 s on 15M rows instead of 60 s.

### Postgres on stock settings

The live server runs on the image's defaults: `shared_buffers` about 160 MB, `max_wal_size` 1 GB, `work_mem` 4 MB, `maintenance_work_mem` 64 MB, against tables of 10 GB (`predictions_log`), 9.2 GB (`invoice_items`), 6.7 GB (`invoice_landing`) and 2.7 GB (`classified_items_output`).
What that costs, read from its statistics since the replay started:

- 64% of page reads were served from shared buffers, the rest from the operating system or disk: 25 billion blocks read.
- 33 GB were written to temporary files by sorts and hashes that did not fit in `work_mem`.
- 1,150 checkpoints were forced by write-ahead log volume against 212 on schedule, because `max_wal_size` is too small for the write rate.
- Client backends wrote 91M buffers themselves, because the background writer could not keep that little memory clean.

On scratch, sizing memory and write-ahead log for the machine gave 30-50% more classify throughput, and `synchronous_commit = off` (an experiment only, see below) another 30%.
`pg_stat_statements` is available in the image but not loaded, so the live server cannot report its own per-statement costs; loading it needs a restart.

## Design or infrastructure

| Limit | Kind | Evidence |
|---|---|---|
| One transaction and about two commits per item in classify and tier 3 | Design | 97% of classify is database wait; set form is about 50 times faster under the same load |
| Classify claim walks finished rows | Design (a missing index) | chunk time 0.89 s to 4.43 s on the live replay; 7.9 s at 8.2M rows on scratch; 0.97 ms with a partial index |
| Postgres on stock settings | Configuration | 64% buffer hit rate, 33 GB of temporary files, 1,150 forced checkpoints; +30-50% when sized |
| Docker Desktop's virtual machine: 7.75 GB of RAM and no SME for the model | Infrastructure of this machine | 65 against 1,540 GFLOPS; tier 3 at 54 per second in the container against 500 on the host |
| Tier-3 model compute | Infrastructure | worker at all twelve cores, Postgres idle, on the live stack |
| Commit latency (write-ahead log flush per commit) | Infrastructure, made visible by the design | disappears in the set form, which commits once per chunk |

## At 10x and 100x

At 10 times the data, 150M lines, on the current code:

- The classify claim breaks first: its per-chunk cost grows with the rows already classified, so the projection from the scratch measurements is 7-33 items per second by the end of a run, weeks for one replay.
  The partial index removes this entirely.
- With the claim fixed, per-item transactions hold classify near the live replay's 385 items per second per worker: about 108 hours for 150M lines on one worker.
- Tier 3, if a third of lines defer to it as in this replay, would see about 48M items: at the live 98 per second, about 136 hours on this machine's CPU.
- Ingest and export stay flat: they are set-based already and were measured flat from 0.2M to 8.2M rows.
- The tables reach roughly 100 GB for `predictions_log` and 90 GB for `invoice_items`; nothing breaks, but every index and every vacuum is ten times larger, and a server sized for 15M will read from disk for most of what it does.

At 100 times, 1.5B lines, the same order of problems at scale, and three more become necessary:

- Partitioning `invoice_items`, `predictions_log` and `invoice_landing` by month, so that retention drops a partition instead of deleting rows one chunk at a time, and so that indexes and vacuums work on one month's data.
- Several worker replicas, which the claim protocol already supports (`FOR UPDATE SKIP LOCKED`), once the per-item round trips are gone and the database is the shared resource.
- Tier-3 compute sized on its own: at 500 items per second per native CPU process, 480M deferred items is about 11 CPU-days, so a GPU or a pool of CPU workers.

## The dashboard and a read replica

The dashboard only reads.
It builds one `PostgresMetricsStore` over a small pool and runs plain `SELECT`s: the rollup through `metric_window` (from migration 012) for the item, prediction, finalized and model-version figures; `invoice_items` directly for the in-flight and failed items and for reviews, through small partial indexes; `audit_entries` for the backlog trend and the cache and tier-3 run figures; `reviewed_examples` and `llm_spend`.
It writes nothing, sets nothing, takes no locks and listens for nothing, and `metric_window` is a `STABLE` SQL function.
Everything that keeps its data current runs on the primary: the triggers on `invoice_items` and `predictions_log`, and the worker's `metrics fold` and `backlog snapshot` chores.
So it does not need to modify the database, and it can run against a physical streaming replica unchanged: the replica carries the rollup tables, the functions and the indexes, and a fold is one transaction, so a read sees it whole or not at all.
A logical replica would also work but is the harder fit: it would need migrations applied on the subscriber, every table the dashboard reads published, and the triggers left inactive there.

What running it against a replica would take:

- **One new setting.** Today the dashboard reads `EINVOICE_DSN`, the same variable the worker uses, so a replica needs its own: `EINVOICE_DASHBOARD_DSN`, secret, falling back to `EINVOICE_DSN` when unset, read in `dashboard/app.py` where it builds its pool.
- **Redaction.** `redact_secrets` and `redact` in `einvoice/config.py` are written for `EINVOICE_DSN` by name, and `einvoice/setup/common.py` lists the secret settings; both would include the new one, so its password never reaches a page or a log.
- **Setup.** `einvoice setup` would ask for the replica's connection string as an optional step, check that it connects, and report whether it is a standby (`pg_is_in_recovery()`).
- **The role.** The dashboard should connect as the read-only `dashboard` role (`docs/runbooks/dashboard.md` creates it with `GRANT einvoice_readonly`); roles are cluster-wide, so a role created on the primary exists on a physical replica.
- **Standby settings.** On the replica, `hot_standby_feedback = on` (or a larger `max_standby_streaming_delay`), because the fold empties `metric_deltas` every minute and vacuum on the primary can otherwise cancel a dashboard query on the replica with a recovery conflict.
  The dashboard shows a failed read as an error and redraws itself on its next refresh, so a cancelled read costs one refresh, not a broken page.
- **Lag.** Figures on a replica are behind by its replication lag; the windows are computed from the dashboard's own clock, so the most recent minutes can read low while the replica catches up.

`einvoice report`, the command-line version of the same figures, already takes `--dsn` and can be pointed at a replica today.

## Proposed changes, ranked by gain against effort

| # | Change | Expected gain | Effort | Risk | Status |
|---|---|---|---|---|---|
| 1 | Partial index for the classify claim, `(arrived_at) WHERE state = 'PENDING'`, as a migration, with a scale test like the export's | Removes the growing scan: classify chunk time stays at its first-hour value; 7.9 s to under 1 ms per claim at 8.2M rows | Small | Low | Built: migration 014 |
| 2 | Size Postgres for its data: `shared_buffers` about a quarter of the database server's RAM, `effective_cache_size` most of the rest, `max_wal_size` 8-16 GB, `work_mem` 32 MB, `maintenance_work_mem` 1 GB, and `pg_stat_statements` loaded; give Docker Desktop's virtual machine more memory on this machine | 30-50% on classify measured; fewer forced checkpoints and temporary files; per-statement costs visible | Small (configuration, one restart) | Low | Built: `compose.yaml` and `einvoice setup`; the 30-50% did not reproduce, see below |
| 3 | Set the tier-3 model's thread count explicitly | Same throughput at 41% of the CPU measured; leaves cores for a second worker | Small | Low | Built: `EINVOICE_TIER3_THREADS`, default 8 |
| 4 | Write classify and tier-3 results per chunk: batch the cache lookups, one `UPDATE ... FROM unnest` for results, one `INSERT ... SELECT FROM unnest` for predictions and cache entries, one transaction per chunk | About 50 times on the database path of classify in the what-if (94 to 4,661 items per second); the classify job then becomes bound by the model again | Medium (the cascade's per-item failure containment and the conformance suite must hold) | Medium | Built |
| 5 | Run two or more worker replicas | 2.0-2.7 times with two workers, measured before change 4; after it, the gain moves to tier 3, which is CPU-bound | None in code; more CPU | Low | Not built; measured again below |
| 6 | Run tier 3 on native hardware (an x86 server, or a GPU) rather than inside Docker on macOS | Up to 5-10 times on tier 3 on this kind of machine (54 to 500 items per second per process measured) | Infrastructure | Low | Not built |
| 7 | `EINVOICE_DASHBOARD_DSN` and the replica wiring above | Takes dashboard reads off the primary | Small | Low | Built |
| 8 | Partition `invoice_items`, `predictions_log` and `invoice_landing` by month | Retention by dropping partitions; bounded index and vacuum work; needed at 100x, not at 10x | Large (keys, foreign keys, triggers, migrations of existing data) | Medium | Not built |
| 9 | `synchronous_commit = off` for the worker's role only | About 30% before change 4, much less after it; a crash can lose the last few hundred milliseconds of committed results, which the claims make safe to redo, but it is a durability trade the deployment must accept | Trivial | A decision, not a defect | Not built |

Changes 1, 2 and 3 are small and independent, and together remove the slowdown that grows with the data and most of the configuration cost.
Change 4 is the one that closes the gap between bare tier-1 inference and the pipeline; it is the largest piece of work and the largest gain.
Changes 5 and 6 are how throughput is bought once the design no longer wastes it, and change 8 is the one that 100 times the data makes unavoidable.

## What was built, and what it measured

Changes 1, 2, 3, 4 and 7 were built in December 2026 and are deployed together by [deploy-throughput-changes.md](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/docs/runbooks/deploy-throughput-changes.md).
Each was measured on its own while it was built, and then all of them together against the code before them.

### How the combined result was measured

The same scratch method as above: Postgres 17 in a container limited to four CPUs, the same seeded sample of 200,000 real lines landed and ingested, the deployed tier-1 bundle and tier-3 model, classify in chunks of 1,000 and tier 3 in chunks of 200, one job at a time, with `pg_stat_statements` and timing around every database call.
"Before" is the code as this analysis found it, run from a separate checkout of that commit; "after" is the code with the five changes, with migration 014 applied to a copy of the same database.
Each pair ran back to back on copies of one database, once on stock Postgres and once on the sizes `compose.yaml` now passes by default.
The live replay's worker used 8 to 12 cores of the same machine throughout, so the absolute rates are low and move by 10-20% from run to run; the ratios and the per-item statement and commit counts do not depend on that load.
The "before" runs classified the first 30,000 or 15,000 items rather than all 200,000, because at their rate the whole set takes most of an hour.

### Combined: classify

With 200,000 items in the database:

| Code | Postgres | Items | Wall time | Items/s | Statements per item | Commits per item | Server time per item |
|---|---|---:|---:|---:|---:|---:|---:|
| before | stock | 30,000 | 315 s | 95 | 6.17 | 1.86 | 0.27 ms |
| before | sized | 30,000 | 336 s | 89 | 6.17 | 1.86 | 0.30 ms |
| after | stock | 200,000 | 153 s | 1,304 | 0.046 | 0.013 | 0.26 ms |
| after | sized | 200,000 | 153 s | 1,311 | 0.046 | 0.013 | 0.26 ms |

With 8.2M items of history loaded first (the scale suite's loader, every one of them finished) and the same 200,000 pending behind them:

| Code | Postgres | Items | Wall time | Items/s | Statements per item | Commits per item | Server time per item | Buffer hit rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| before | stock | 15,000 | 243 s | 62 | 6.19 | 1.86 | 5.6 ms | - |
| before | sized | 15,000 | 236 s | 64 | 6.19 | 1.86 | 5.3 ms | - |
| after | stock | 200,000 | 230 s | 872 | 0.047 | 0.013 | 0.68 ms | 89.7% |
| after | sized | 200,000 | 194 s | 1,031 | 0.047 | 0.013 | 0.50 ms | 98.0% |

Classify is 14 to 15 times faster at 200,000 items and 14 to 16 times faster at 8.2M.
The statements fall from about six per item to one per 22 items, and the commits from almost two per item to one per 77.
At 8.2M the "before" server time is the claim walking the finished rows, 5.3-5.6 ms per item; with the index it is gone, and what is left at 8.2M against 200,000 is reading larger tables and indexes.
A later run of the same "after" classify at 8.2M on the sized server, 150,000 items, reached 2,016 items/s, which is the size of the run-to-run swing the live worker's load causes.
`einvoice migrate` applied 014 in 2.2-2.4 s on the 200,000-item database and 3.2-3.4 s on the 8.2M one.

### Combined: tier 3

On the database the sized classify run above left, 64,409 items awaiting tier 3, the first 20,000 of them, on the host:

| Code | Threads | Wall time | Items/s | Statements per item | Commits per item | Model time | Database time |
|---|---|---:|---:|---:|---:|---:|---:|
| before | onnxruntime's choice | 318 s | 63 | 7.10 | 2.02 | 35 s | 276 s |
| after | 8, the new default | 74 s | 271 | 0.16 | 0.040 | 39 s | 32 s |
| after | onnxruntime's choice | 74 s | 271 | 0.16 | 0.040 | 39 s | 33 s |

Tier 3 is 4.3 times faster, and the model is now half its time rather than a tenth.

### Combined: two workers

Two classify jobs side by side on the "after" code and the sized server, sharing one database of 200,000 pending items, finished it in 84.3 s, 1,198 and 1,174 items/s each and 2,371 together: 1.81 times one worker's 1,311.
Postgres's own time per item rose from 0.26 to 0.38 ms with two writers, so the server is starting to be shared, but a second worker is still nearly a second worker's worth of throughput.

### Item by item

**1. The classify claim's index (migration 014).**
Measured on the scale suite's synthetic mix at 15M items with 1M pending behind them, four CPUs and `shared_buffers` 1GB:

| | Before | After |
|---|---:|---:|
| Planning and running a claim of 1,000 | 9.5 to 17.6 s | 2.8 ms |
| Rows read and discarded | 15,020,000 | 0 |
| `claim_pending(1000)` as the worker calls it, median | 9.79 s | 0.36 s |
| Applying the migration | - | 4.7 to 6.7 s |

The claim also names its states as literals in its SQL, because Postgres uses a partial index only when it can prove the query asks for a subset of its rows, which a generic plan, the kind a long-running worker's prepared statements end up with, cannot prove from a bound parameter.
The same change makes the tier-3 claim's partial index hold under generic plans too.
[apply-migration-014.md](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/docs/runbooks/apply-migration-014.md) has the details.

**2. Postgres sized for its data.**
The analysis above expected 30-50% more classify throughput from sizing, and that did not reproduce.
On the old write path, alternating stock and sized servers twice each over 20,000 to 30,000 items:

| History | Stock | Sized |
|---|---:|---:|
| 200,000 items | 99 to 101 items/s | 91 to 98 items/s |
| 8.2M items | 81 to 90 items/s | 87 to 93 items/s |

The original comparison was one run of each, taken at different times under a different load from the live worker, and the old path waits on one write-ahead log flush per commit, which no buffer size shortens.
On the new write path, where the database's own work is what is left, sizing gives nothing at 200,000 items (1,304 against 1,311 items/s) and 18% at 8.2M (872 to 1,031 items/s), where the buffer hit rate rises from 89.7% to 98.0%.
So sizing is worth having for data that outgrows stock memory, and for what it removes on the live server (the spilled sorts and forced checkpoints above), but it is not where the throughput came from.
`pg_stat_statements` is now loaded by the stack's Postgres, so the live server can report its own per-statement costs.

**3. Tier-3 threads.**
`EINVOICE_TIER3_THREADS` sets the tier-3 model's thread count; unset, it is 8, or the CPUs the process may use when fewer, and `0` leaves the choice to onnxruntime.
Measured in the deployed image inside Docker Desktop's virtual machine, 3,000 invented descriptions in chunks of 200:

| Threads | Items/s | CPU | Items per CPU-second |
|---:|---:|---:|---:|
| 4 | 137 to 143 | 343% | 41 |
| 8 | 161 | 586% | 27.5 |
| onnxruntime's choice | 118 to 125 | 716 to 754% | 16 |

8 is the fastest and the cheapest per item of the settings near its speed; 4 gives 87% of it for 59% of the CPU, the better choice when a second worker shares the machine.
On the host, outside the virtual machine, the setting made no difference to throughput (271 items/s either way, above), so the default matters where the model runs in a container, which is how it is deployed.
[tier3-model.md](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/docs/runbooks/tier3-model.md#its-threads) has the full table.

**4. Results written per chunk.**
Classify and tier 3 write each cascade chunk's results in one transaction: one `UPDATE ... FROM unnest` of `invoice_items`, one `INSERT ... SELECT FROM unnest` into `predictions_log`, one cache lookup and one cache write per round.
Measured alone, on stock Postgres with 200,000 items:

| Job | Before | After |
|---|---:|---:|
| classify | 91 to 100 items/s | 1,213 to 1,379 items/s |
| tier 3, 20,000 items | 68 items/s | 285 items/s |

A chunk whose write fails is written again one result at a time, so only a refused result stays claimed for the janitor, as before.
It is still short of the what-if's 4,661 items/s, because the what-if left out the claim, the cache, the model and the metrics read the job makes each chunk.

**7. `EINVOICE_DASHBOARD_DSN`.**
The dashboard reads it, falling back to `EINVOICE_DSN`, and `einvoice setup` asks for it optionally and reports whether it is a standby.
It moves load rather than removing it, so there is nothing to measure here; [dashboard.md](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/docs/runbooks/dashboard.md#reading-from-a-replica) covers running against a replica.

### What limits throughput now

Classify is no longer the bottleneck.
At about 1,300 items/s on one worker, under load, it would classify the 15.25M-line replay in about 3.3 hours against the 11 hours it took.
Its time now splits 75% database, 18% model and 7% Python.
About half of that database time is Postgres's own work (0.26 ms per item: the `invoice_items` update and its metric triggers, the claim and the per-chunk metrics read), and the rest is the round trips of about 46 statements per chunk, no longer a commit per item.

Tier 3 is the bottleneck, and within it the model.
In this sample 32% of classified lines were deferred to tier 3 (64,409 of 200,000), so one classify worker at 1,311 items/s hands tier 3 about 420 items/s.
Tier 3 on the host reached 271 items/s, half of it model time; inside the deployed image the model alone runs at about 161 items/s on 8 threads, against about 520 on the host, so a deployed tier 3 runs at roughly 130-160 items/s, a third of what classify feeds it.
For the replay that is about 4.9M deferred items, 8.5 to 10.5 hours of tier 3 against 3.3 of classify.

What moves it is change 6, tier 3 on hardware without a virtual machine in between, or a GPU, then change 5, more tier-3 workers on more cores, and above both a smaller or quantized tier-3 model, which is a model change with its own evaluation, not a pipeline one.
The database is not the limit at this scale: two classify workers scaled 1.81 times, and Postgres's per-item work is under a millisecond.
