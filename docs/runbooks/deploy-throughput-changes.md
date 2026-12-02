# Deploying the throughput changes to a stack with data

Five changes ship together, and this is the order to put them on a running Compose stack that already holds history.
They are measured in [performance-and-scaling.md](../performance-and-scaling.md#what-was-built-and-what-it-measured).

| Change | What it needs on deploy |
|---|---|
| Classify and tier 3 write their results, and the cache, once per chunk | The new images; nothing in the database |
| Migration 014, the classify claim's index | One `einvoice migrate`, which reads `invoice_items` once |
| Postgres sized by `EINVOICE_PG_*`, with `pg_stat_statements` loaded | Recreating the `postgres` container, which restarts the server, and creating the extension once |
| `EINVOICE_TIER3_THREADS` | Nothing: unset, it is 8, or the CPUs the worker may use when fewer, counting its container's CPU limit |
| `EINVOICE_DASHBOARD_DSN` | Nothing: unset, the dashboard reads `EINVOICE_DSN` as before |

No table changes shape, so the previous images run against the database the new ones leave behind.

## Before you start

Tag the images now running, so rolling back is a tag rather than a rebuild:

```bash
docker image tag einvoice:dev "einvoice:rollback-$(date +%Y%m%d)"
docker image tag einvoice-dashboard:dev "einvoice-dashboard:rollback-$(date +%Y%m%d)"
```

If your `.env` sets `EINVOICE_IMAGE_TAG` or `EINVOICE_DASHBOARD_TAG`, tag the images those name instead.

Choose Postgres's sizes.
`einvoice setup` proposes them from the memory and CPUs the Docker engine has; [container-deployment.md](container-deployment.md#sizing-postgres) explains each.
A `.env` that sets none of them gets `compose.yaml`'s defaults, sized for a server that gives Postgres about 8 GB and 8 CPUs.
On a Docker Desktop virtual machine of 7.75 GB that also runs the worker and the dashboard, set what setup proposes for it, not the defaults:

```bash
EINVOICE_PG_SHARED_BUFFERS=960MB
EINVOICE_PG_EFFECTIVE_CACHE_SIZE=2944MB
EINVOICE_PG_WORK_MEM=12MB
EINVOICE_PG_MAINTENANCE_WORK_MEM=192MB
```

The other `EINVOICE_PG_*` values keep their defaults there: they are disk and CPU, not memory.
`max_wal_size` 8GB lets the write-ahead log hold up to 8 GB between checkpoints, so check the volume has that free (`docker system df -v`).

Leave `EINVOICE_TIER3_THREADS` unset unless a second worker shares the machine, where `4` is the better choice ([tier3-model.md](tier3-model.md#its-threads)).
Set `EINVOICE_DASHBOARD_DSN` only to point the dashboard at a read replica ([dashboard.md](dashboard.md#reading-from-a-replica)).

## Procedure

1. Build the images from the commit that carries these changes.
   The dashboard sits behind the `dashboard` Compose profile, so a plain `docker compose build` would leave its image as it was.

   ```bash
   docker compose --profile dashboard build
   ```

2. Stop the worker and the dashboard.
   The worker has `stop_grace_period` (120 s) to finish the chunk it holds; a chunk cut off is written whole or not at all, and its claims are requeued by the janitor, so nothing is lost.
   Naming the dashboard stops it without its profile, since Compose acts on a service named on the command line whatever profile it sits behind.

   ```bash
   docker compose stop worker dashboard
   ```

3. Recreate Postgres with its new settings.
   Compose sees the changed command and replaces the container on the same volume, and Postgres starts again on its existing data.
   Take a checkpoint first: a server stops by writing one, and Docker gives the `postgres` service 10 seconds before it kills it, after which the next start replays the write-ahead log instead.

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "CHECKPOINT;"
   docker compose up -d postgres
   docker compose exec postgres psql -U einvoice -d einvoice -c "SHOW shared_buffers;" -c "SHOW shared_preload_libraries;"
   ```

4. Create `pg_stat_statements` once, since the volume predates the init script that creates it on a fresh one.

   ```bash
   docker compose exec postgres psql -U einvoice -d einvoice -c "CREATE EXTENSION IF NOT EXISTS pg_stat_statements;"
   ```

5. Apply migration 014.
   It prints `014_classify_claim_index.sql` when it commits; [apply-migration-014.md](apply-migration-014.md) says what it locks and how to check the claim uses it.

   ```bash
   docker compose run --rm einvoice migrate
   ```

6. Start everything, and confirm the worker's settings.

   ```bash
   docker compose --profile dashboard up -d
   docker compose run --rm einvoice config show
   ```

   `config show` reports whether `EINVOICE_TIER3_THREADS` and `EINVOICE_DASHBOARD_DSN` are set, the second redacted.

7. Watch the first chunks.
   With a backlog, a classify chunk of 1,000 should take about a second rather than the several it took on the previous images.

   ```bash
   docker compose run --rm einvoice report --since-hours 1
   ```

## Expected downtime

The pipeline stops from step 2 to step 6, and the dashboard with it.

| Step | Measured | What it depends on |
|---|---:|---|
| Stopping the worker | seconds, at most 120 s | the chunk it holds; a chunk is now one transaction of about a second |
| Recreating Postgres | 1 to 3 s | the write-ahead log written since the last checkpoint, which the shutdown has to flush |
| Migration 014 | 4.7 to 6.7 s at 15M items | the size of `invoice_items` on disk |

The Postgres figures were measured on a scratch Postgres 17 container limited to four CPUs, with 8.6 GB of data and `shared_buffers` 2GB: stopping took 0.8 to 1.5 s and starting 0.4 to 1.6 s, including straight after a classify run that had written 980 MB of write-ahead log since the last checkpoint.
The migration's figures are from 15M items ([apply-migration-014.md](apply-migration-014.md#what-it-costs)); the same run took 3.2 to 3.4 s at 8.2M items.
So the whole change costs under a minute of stopped pipeline beyond the time it takes to type the steps; on a slower disk, scale the migration by the size of `invoice_items`.

## Rolling back

Each change rolls back on its own.

- **The code.** Set `EINVOICE_IMAGE_TAG` and `EINVOICE_DASHBOARD_TAG` in `.env` to the tags you created above, then `docker compose up -d worker dashboard`.
  The previous code reads and writes the same tables, one item at a time, and ignores both new settings.
  While they are set, do not run `docker compose build`: it builds into the image `EINVOICE_IMAGE_TAG` names, and so overwrites the rollback image with whatever is checked out.
  Return them to what they were before building again.
- **The Postgres settings.** Remove the `EINVOICE_PG_*` lines from `.env` and check out the previous `compose.yaml`, then stop the worker and `docker compose up -d postgres`; the restart costs what step 3 cost.
  Keeping the new `compose.yaml` and only removing `.env` lines keeps its defaults, not stock Postgres.
- **`pg_stat_statements`.** The extension can stay.
  With the library no longer preloaded, reading its view fails, and nothing in the pipeline reads it; `DROP EXTENSION pg_stat_statements;` removes it.
- **Migration 014.** It is an index only, and the previous code runs with it in place; [apply-migration-014.md](apply-migration-014.md#rolling-back) has the two statements that remove it.
