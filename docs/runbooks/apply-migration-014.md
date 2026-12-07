# Applying migration 014 to a deployment with data

Migration `014_classify_claim_index.sql` adds one index, `idx_items_pending_claim`, on `invoice_items (arrived_at)` for `PENDING` rows only.
It changes no table and no data, and the code that ships with it claims pending items through that index.
On an empty database it takes well under a second; on a deployment with history it reads `invoice_items` once, which takes seconds, during which the pipeline cannot write to that table.

## Why it exists

The classify claim takes the oldest pending items first.
Without an index holding only pending rows, Postgres walked `idx_items_arrived_at` from the oldest row and discarded every item already classified before it reached a pending one, so a claim grew slower the more history the table held.
On the 15.25M-line replay a classify chunk took 0.89 s in its first hour and 4.43 s in its last, with the same work per item.
The new index holds exactly the claimable rows, and an item leaves it the moment it is claimed, so the claim costs the same at the end of a backlog as at its start.

The claim also names its states in the SQL rather than passing them as a parameter.
Postgres uses a partial index only when it can prove the query asks for a subset of the index's rows, and a plan it caches and reuses for any parameter value cannot prove that; such plans are what a long-running worker ends up with.
The same change makes the tier-3 claim's use of `idx_items_tier3_queue` hold under those plans too.

## What it costs

Measured on one laptop, Postgres 17 in a container limited to four CPUs with `shared_buffers` 1GB, on the scale suite's synthetic mix (`einvoice.tests.scale.load`, 15M items, a 3.7 GB table and 6.9 GB with its indexes):

| What | Before 014 | After 014 |
|---|---:|---:|
| Planning and running the claim of 1,000 items, with 1M pending behind 15M finished | 9.5 to 17.6 s | 2.8 ms |
| Rows read and discarded by that claim | 15,020,000 | 0 |
| Shared buffers it touched | 680,701 | 3,005 |
| `claim_pending(1000)` as the worker calls it, median | 9.79 s | 0.36 s |

The last row includes marking the 1,000 rows claimed, which the index does not change.

| `einvoice migrate` applying 014 | `maintenance_work_mem` 64MB (stock) | 512MB |
|---|---:|---:|
| 15M items, nothing pending | 6.7 s | 4.7 s |
| 15M items, 1M pending | 6.1 s | 5.5 s |

The time is reading the table; the index itself is small, since it holds only pending rows.
A table that is not in memory, or a slower disk, takes longer, roughly in proportion to the table's size on disk: check it with `SELECT pg_size_pretty(pg_relation_size('invoice_items'));`.

## Procedure

1. Build the image from the commit that carries 014.

   ```bash
   docker compose build
   ```

2. Stop the worker.
   The worker applies pending migrations itself when it starts, so a worker started on the new image would build the index on its own; stopping it first keeps the moment yours and leaves nothing claiming while the table is locked.

   ```bash
   docker compose stop worker
   ```

3. Apply the migration.

   ```bash
   docker compose run --rm einvoice migrate
   ```

   It prints `014_classify_claim_index.sql` when it commits.
   It runs in one transaction under the schema-migration lock, and `CREATE INDEX` blocks writes to `invoice_items` but not reads, so the dashboard keeps answering.

4. Start the worker.

   ```bash
   docker compose up -d worker
   ```

5. Check that the claim uses the index.
   With items pending, the plan names `idx_items_pending_claim` and shows no `Rows Removed by Filter`:

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "EXPLAIN (ANALYZE, BUFFERS) SELECT id FROM invoice_items WHERE state IN ('PENDING') ORDER BY arrived_at ASC LIMIT 1000;"
   ```

   With nothing pending the plan may read another index; that is the planner choosing the cheapest way to find nothing, and it changes once a batch arrives.

## Rolling back

Rolling back is restarting the worker on the previous image tag; the index stays.
The previous code claims with a bound array parameter, so it uses the index whenever Postgres plans the claim for the values given, which is what a fresh connection does, and falls back to its old plan otherwise.
It costs only the index's upkeep on each insert and claim, and there is no down-migration.
To remove it anyway, with the worker stopped:

```bash
docker compose exec postgres psql -U einvoice -d einvoice -c "DROP INDEX IF EXISTS idx_items_pending_claim;" -c "DELETE FROM schema_migrations WHERE filename = '014_classify_claim_index.sql';"
```
