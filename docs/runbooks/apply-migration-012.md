# Applying migration 012 to a deployment with data

Migration `012_metric_rollups.sql` adds the dashboard's metric rollup: the `metric_rollup` and `metric_deltas` tables, the triggers that keep them current, a stored `predictions_log.escalated` column, and a backfill that counts every row already in `invoice_items` and `predictions_log`.
The column is added empty: rows that predate the migration keep it `NULL` until `einvoice metrics backfill-escalated` stores it, online, after the worker is back (step 8).
It also drops `idx_items_finalized`, which nothing reads any more.
On an empty database it takes well under a second; on a deployment with history it takes minutes, during which the pipeline cannot write.
This run-book is the procedure for that second case.

## What it locks, and for how long

The migration runs in one transaction and starts by locking `invoice_items`, then `predictions_log`, both in `ACCESS EXCLUSIVE` mode.
It holds both until it commits, so the backfill counts exactly the rows the new triggers will never see.
While it runs, nothing can read or write either table: the worker cannot claim, record or export, and any dashboard panel that reads them waits.
Writes to `invoice_landing` are not blocked, so the tax authority's loader keeps delivering and the worker ingests that backlog once it is back.

Measured with `python -m einvoice.tests.scale.bench_rollup --rows 15000000` (one laptop, Postgres 17, `shared_buffers` 1GB, 15M items and 5.8M predictions, tables larger than memory):

| Part | First rehearsal | This migration |
|---|---:|---:|
| Whole migration, as `einvoice migrate` runs it | 2,133 s | 127 s |
| of which storing `escalated` on every existing prediction | 2,053 s | not done here |
| of which the item backfill (scales with items) | 114 s | 109 s |
| of which the prediction backfill (scales with predictions) | 34 s | 26 s |
| `einvoice metrics backfill-escalated` afterwards, online | - | 738 s |

Each part was timed alone, so the parts add up to more than the whole.
The first rehearsal stored `escalated` with one `UPDATE` inside the migration, and that one statement took 35 minutes with both tables locked: about five million random, non-HOT updates on a table that no longer fit in memory, roughly fifteen times what a linear extrapolation from 2M items had predicted.
That `UPDATE` now runs afterwards as `einvoice metrics backfill-escalated`, in short transactions alongside the worker; at 15M it stored 5,786,758 rows and wrote no metric delta.
Plan a window of 15 minutes for the migration; a host with slower disks than a laptop's SSD takes longer, so rehearse on hardware like the deployment's first.

## Procedure

1. Build both images from the commit that carries 012; the dashboard's code changed too, so its image must be rebuilt, not only the worker's.

   ```bash
   docker compose build
   docker compose --profile dashboard build dashboard
   ```

2. Stop the worker and the dashboard, so nothing holds or waits on the two tables when the migration asks for them.
   The worker applies pending migrations itself when it starts, so a worker left running on the new image would start the migration on its own, at a time you did not choose.

   ```bash
   docker compose stop worker
   docker compose --profile dashboard stop dashboard
   ```

   Leaving the dashboard running is acceptable: its panels hang until the migration commits.

3. Check that nothing else is connected to the database, apart from your own session and the tax authority's loader.

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT pid, application_name, state, query_start FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid();"
   ```

4. Check that the database's volume has free space of at least twice the current size of `predictions_log`.
   `einvoice metrics backfill-escalated` in step 8 writes a new version of every row that predates the migration, so until autovacuum reclaims the old ones the table can take about twice its size, and the write-ahead log carries the rewrite as well.
   Running out of disk part-way stops the backfill; running out during the migration aborts it and rolls it back, which loses the whole window.

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT pg_size_pretty(pg_total_relation_size('predictions_log'));"
   docker compose exec postgres df -h /var/lib/postgresql/data
   ```

   The first prints the table's size with its indexes; the second the free space (`Avail`) on the filesystem holding the data directory.
   On Docker Desktop that filesystem is the virtual machine's disk, which `docker system df` shows from the host's side: its `Local Volumes` line is how much the volumes already use of it.
   If the free space is short, grow the disk or free space first; do not start the migration.

5. Apply the migration.
   `einvoice migrate` takes the schema-migration lock and runs the file on a connection with no `lock_timeout` and no `statement_timeout`; do not set either for the role, or the run aborts part-way and rolls back, losing its time.

   ```bash
   docker compose run --rm einvoice migrate
   ```

   It prints `012_metric_rollups.sql` when it commits.

6. Refresh the planner's statistics on the two tables the migration changed; this does not block the pipeline.

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "VACUUM (ANALYZE) predictions_log;" -c "VACUUM (ANALYZE) invoice_items;"
   ```

7. Start the worker and the dashboard.

   ```bash
   docker compose up -d worker
   docker compose --profile dashboard up -d dashboard
   ```

8. Once the worker is back, store `escalated` on the predictions that predate the migration.
   It runs online alongside the worker: each chunk of 50,000 prediction ids is its own short transaction, it moves no dashboard figure, and running it again stores only what is left.

   ```bash
   docker compose run --rm einvoice metrics backfill-escalated
   ```

   It prints how many rows await it, a line per chunk, and a total that should end `0 left unset`; at 15M items it took 738 s.
   Nothing waits on it: until it reaches a row, a trigger in the database stores that row's `escalated` the moment its item's `final_source` changes or the item is deleted, so `purge` and every other write stay exact without it.
   It is still worth finishing, because it takes that per-item work off every finalization and every purge, and leaves no row without a stored value.

9. Check that the worker came up, `einvoice report` answers, and the dashboard's page loads with figures matching the report.

   ```bash
   docker compose logs worker
   docker compose run --rm einvoice report --since-hours 24
   ```

## Rolling back

Rolling back is restarting on the previous image tags; the migrated schema stays.
The previous code runs correctly on it:

- Its worker inserts predictions without naming `escalated`, and the column's `BEFORE INSERT` trigger fills it from the item's `final_source`, the way the new code relies on too.
- Its `purge` deletes items whose predictions have no stored `escalated` yet, and that stays exact: the database trigger that stores those rows before their item is deleted runs whichever image deletes.
- The triggers fire under the previous worker as well, so the rollup stays exact, but it has no `metrics fold` chore, so nothing folds `metric_deltas` and it grows for as long as the previous image runs: about 97,000 rows per minute of classify work, measured at 290 items a second.
  Every dashboard read sums that table whole, so the new dashboard slows as it grows.
  The new image's first fold clears the backlog; to clear it sooner, run one fold from the new image while the previous one serves:

  ```bash
  EINVOICE_IMAGE_TAG=<new image tag> docker compose run --rm einvoice metrics fold
  ```

  It prints how many delta rows it folded.
  Without the new image at hand, the same fold in `psql`, in one transaction under the fold's own advisory lock:

  ```bash
  docker compose exec postgres psql -U einvoice -d einvoice -v ON_ERROR_STOP=1 -1 -c "SELECT pg_advisory_xact_lock(-745023232930046257);" -c "WITH moved AS (DELETE FROM metric_deltas RETURNING metric, hour, key, items, total, last_seen) INSERT INTO metric_rollup AS r (metric, hour, key, items, total, last_seen) SELECT metric, metric_bucket(hour), key, sum(items), sum(total), max(last_seen) FROM moved GROUP BY 1, 2, 3 ON CONFLICT (metric, hour, key) DO UPDATE SET items = r.items + EXCLUDED.items, total = r.total + EXCLUDED.total, last_seen = GREATEST(r.last_seen, EXCLUDED.last_seen);" -c "DELETE FROM metric_rollup WHERE items = 0;"
  ```

  The number is `lock_key("metrics-fold")` from `einvoice/adapters/postgres/locks.py`, so this fold never runs beside the worker's.
- Its dashboard reads `invoice_items` and `predictions_log` directly, which are unchanged; with `idx_items_finalized` gone, its windowed reads by `finalized_at` (throughput, model versions, category drift and counts) scan more of `invoice_items`, so they are slower, not wrong.
- Its export reads `idx_items_owed_new`, from migration 011, which 012 leaves alone.

There is no down-migration, and none is needed for the previous code to run.

## Running the pipeline by hand, without the worker

The worker folds the metric deltas once a minute.
Anyone who runs `classify`, `tier3 run` or `output` by hand with the worker stopped leaves their deltas unfolded, which is exact but makes every dashboard read sum them; fold them afterwards:

```bash
docker compose run --rm einvoice metrics fold
```
