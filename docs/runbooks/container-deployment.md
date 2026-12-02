# Container Deployment Run-Book

Covers running the e-invoice classification pipeline with Compose: build the image, fill in `.env`, bring the stack up, and the day-to-day procedures an operator runs against a live deployment.

---

## Overview

There are two images: `einvoice` for the worker and every operator command, and `einvoice-dashboard` for the metrics page.
This run-book covers `einvoice`; the dashboard has its own, `dashboard.md`, because the page ships without authentication.

**The `worker` service runs every job itself, in a round-robin loop, and a command typed by hand runs the identical image on the identical `.env`.**
`docker compose run --rm einvoice <command>` calls the same handler the worker calls internally, so there is no second code path to keep in step.
A `command_runs` row's `trigger` column tells the two apart: `worker` for a job the loop ran, and whatever `EINVOICE_TRIGGER` names for a command run by hand.

---

## Prerequisites

Docker with the `docker compose` plugin (not the standalone `docker-compose` binary).
Nothing else is installed on the host, unless you write `.env` with `einvoice setup`, which runs from the repository's venv.

---

## Build

```bash
docker build --build-arg IMAGE_TAG=einvoice:1.2.3 -t einvoice:1.2.3 .
```

Pass the tag as a build argument, not only as `-t`.
The `Dockerfile` stamps it into the image as `EINVOICE_IMAGE_TAG`, and that is what every audit row's `image_tag` column records.
Without `--build-arg IMAGE_TAG` it defaults to `einvoice:dev`, whatever `-t` says.

`docker compose build` does the same, reading the tag from `EINVOICE_IMAGE_TAG` in `.env` if it is set there.

---

## Configuration

### Writing `.env` with `einvoice setup`

On one machine, with the repository checked out and its venv installed (the Setup section of `AGENTS.md`), `einvoice setup` asks for each setting, checks it, and writes `.env`:

```bash
python -m einvoice setup
```

It asks, in order, for:

- **The database.** Postgres is the only type. The stack's own container is the default: it keeps a `POSTGRES_PASSWORD` already in the file or generates one, and writes `EINVOICE_DSN` with the same password, so the two stay in step. If the `einvoice_pgdata` volume already exists it asks for the password the volume was created with, because Postgres keeps that one. An external server takes a connection string, read without echo, and is test-connected from the host. A server on this machine is `host.docker.internal` from inside a container; `compose.yaml` maps that name to the host on Linux too, where Docker does not provide it by itself.
- **Postgres's sizes**, for the stack's own container only.
  It reads the memory and CPU count the Docker engine has (`docker info`, or this machine's when Docker cannot answer), proposes the `EINVOICE_PG_*` sizes for them, and shows each beside the value already in the file; "Sizing Postgres" below says how they are chosen.
  It writes them only if you agree, and its default is to keep sizes the file already holds.
- **The dashboard's connection string**, optional: a read replica's, for the page to read from instead of the pipeline database.
  It is test-connected from the host and reported as a standby or a primary; Enter keeps what the file holds and `none` clears it.
  [dashboard.md](dashboard.md#reading-from-a-replica) covers the replica.
- **The country pack and the threshold policy.** A policy measured against a different tier-1 bundle than the one chosen is pointed out.
- **Each tier's artifact.** It lists the directories under `models/` that have a manifest. For one missing its weights it names the host directory and the files the manifest expects, and waits until they are copied. It then loads the artifact with the tier's own loader, against the pack's taxonomy and the run's normalization, which is the check the worker makes at start. `EINVOICE_NORMALIZATION` is set from the tier-1 bundle, since the worker refuses any other. A tier-2 index takes the embedding model under `models/embedding/` that it was built against.
- **Tier 3**: none, a fine-tuned model, or the LLM. For the LLM it asks for the endpoint, the model, the key (read without echo), parallel calls, lines per request, effort, timeout, prices and monthly cap, and checks them as the worker would. It sends nothing to the model.
- **Intake rules**: the pack's, or none.

It then shows the change to `.env`, with secrets masked, and asks before writing.
The file is written readable by its owner only.
Comments are kept, and retention, drift and worker settings keep what the file already holds.
An unset value is written as `# NAME=` with nothing after it, a secret included, so a cleared key or password does not stay behind in a comment and `deploy/demo/walkthrough.sh` does not turn a cleared model line back on.
Values are read the way compose reads them (the last assignment wins, ` #` starts a comment), and a value compose would interpolate is written quoted.
Answers in an `--answers` file are read as text, so `0123` stays `0123`.
It does not touch the database: the worker applies the migrations and promotes the pack's taxonomy and policy on its first start.
Choosing no tier-2 index runs the tier-2 placeholder, as an unset `EINVOICE_TIER2_INDEX` always does; running without tier 2 is the worker's `--no-tier2`.

To repeat a setup without questions, put the answers in a YAML file keyed by question and pass `--answers FILE`; `--yes` lets it replace an existing `.env`.
A key it does not know is refused, and a question with no answer and no default stops the run before anything is written.

```yaml
database_location: compose
postgres_password: the-volume-password
country_pack: profiles/example
threshold_policy: v1.yaml
tier1_model: svc-cal-80000-20260928-2bf0ee33
tier2_index: minilm-500
tier3: none
intake_rules: yes
```

The other keys are `database`, `dsn`, `database_unreachable` (`keep` an external server the host cannot reach), `postgres_sizing` (`write` the proposed sizes or `keep` the file's), `dashboard_dsn`, `dashboard_unreachable` (`keep` a dashboard connection string the host cannot reach), `embedding_model`, `tier3_model`, `write`, and `llm_endpoint`, `llm_model`, `llm_api_key`, `llm_concurrency`, `llm_lines_per_request`, `llm_effort`, `llm_timeout_seconds`, `llm_prices`, `llm_monthly_cap_usd`.
An answers file holding a password or a key is as secret as `.env` itself.

### Writing `.env` by hand

```bash
cp .env.example .env
```

Set the two values with no safe default:

- `POSTGRES_PASSWORD` - the Compose stack refuses to start without it.
- `EINVOICE_DSN` - the same password, inside the connection string the application uses. Its host is `postgres`, the Compose service name, never `localhost`.

Never commit the filled-in file; `.env` is in `.gitignore`.
On a real host the password belongs in a Docker secret or an OS secrets manager, and in Key Vault behind a managed identity in the cloud.

`docker compose` reads this one `.env` for its own interpolation and, through `env_file: .env` on every service, for what each container receives.
Shell variables do not reach a container: to change a value for one command, pass `-e NAME=value` to `docker compose run`.

Confirm the file resolves as expected:

```bash
docker run --rm --env-file .env einvoice:1.2.3 config show
```

`config show` prints the effective configuration with secrets redacted and where each value came from.
It never touches the database, so it works before the stack is up and when the DSN is the thing that is wrong.

### Choosing what each tier runs

`.env.example` names four artifact lines, as paths under `/models`, which `compose.yaml` bind-mounts read-only from `./models` on the host:

| Variable | Shipped manifest |
|---|---|
| `EINVOICE_TIER1_MODEL` | `/models/tier1/svc-cal-80000-20260928-2bf0ee33` |
| `EINVOICE_TIER2_INDEX` with `EINVOICE_EMBEDDING_MODEL` | `/models/tier2/minilm-500` with `/models/embedding/minilm-l12-multilingual` |
| `EINVOICE_TIER3_MODEL` | `/models/tier3/distilbert-5000` |

`models/` commits each artifact's manifest and parity fixture and ignores its weights, so a fresh clone has the directories without the files.
That is why all four lines ship commented out:

- **Unset**, a tier runs the placeholder `StubClassifier` (tiers 1 and 2), or no tier 3 at all, which leaves deferred items in `AWAITING_TIER3`.
- **Set to a directory missing its weights**, the worker refuses to start, and the restart policy repeats the refusal.

Uncomment a line only once its weights are in place under `models/`; each tier's run-book says how to build or obtain one: `tier1-model-bundle.md`, `tier2-semantic-index.md`, `tier3-model.md`.
A tier-2 index needs the embedding model it was built against, so those two lines change together.

Tier 3 can instead be an LLM on Microsoft Foundry, configured by the `EINVOICE_TIER3_LLM_*` lines in `.env.example` in place of `EINVOICE_TIER3_MODEL`; setting both refuses the start.
It sends each escalated line's raw description to the provider configured, under a monthly spend cap, and [tier3-model.md](tier3-model.md#an-llm-as-tier-3) covers the setup, the data-handling decision it needs and how its threshold policy is read.

The country pack (`EINVOICE_COUNTRY_PACK`, `profiles/example` by default) selects taxonomy `v1` and threshold policy `thresholds/v1.yaml` inside it, and `.env.example` sets `EINVOICE_NORMALIZATION=conservative`.
Those defaults match the shipped artifacts, which were all built on `conservative` input.
A policy holding per-band operating points measured on canonical-form (`canonical-v1`) artifacts is a later version in the pack, not its default, and it does not describe the shipped artifacts.
A canonical deployment is a procedure rather than a flag - rebuilt artifacts, `EINVOICE_NORMALIZATION`, intake rules, the worker started with `--no-tier2`, and that policy - and [`reference-data-changes.md`](reference-data-changes.md#switching-to-the-canonical-normalization) carries it.
Leaving `EINVOICE_TIER2_INDEX` unset is not the same as running without tier 2: it runs the tier-2 placeholder.

Intake rules run only when `EINVOICE_INTAKE_RULES` names a file, for example `profiles/example/intake_rules/v1.yaml`.

---

## Bring Up the Stack

```bash
docker compose build
docker compose up -d
docker compose ps
```

`build` builds `worker`, the only service with its own `build:` section; `einvoice` and `demo-loader` reference the same image.
`up -d` starts `postgres` and `worker` only: `einvoice`, `demo-loader` and `dashboard` sit behind profiles, so a bare `up` never leaves a one-shot job running or exposes the dashboard.

Wait for `worker` to report `healthy`.
Its healthcheck requires `/tmp/einvoice-worker-heartbeat` to have been touched within ten minutes, so `healthy` means the loop has run, which on a fresh database means migrations and the reference-data bootstrap are done.

```bash
docker compose logs worker
```

On a fresh clone against an empty database, with no artifact lines set, the application lines read:

```
tier 1: stub-tier1 stub-tier1-1
tier 2: stub-tier2 stub-tier2-1
tier 3: off
applied 001_initial_schema.sql
applied 002_readonly_role.sql
applied 003_output_and_review.sql
applied 004_retention_and_purge_runs.sql
applied 005_landing_notify.sql
applied 006_cache_normalization_key.sql
applied 007_out_of_scope_and_intake_lineage.sql
applied 008_metrics_indexes.sql
promoted taxonomy v1 (nothing was current)
promoted threshold policy v1 (nothing was current)
```

The tier lines name what the worker actually loaded, as `name version` from each artifact's manifest - for example `tier 1: tier1.svc-cal svc-cal-80000-20260928-2bf0ee33`.
A `stub-` name means the placeholder is running, whatever you meant `.env` to say, which is the quickest check that a mounted artifact was picked up.
When `EINVOICE_INTAKE_RULES` is set, an `intake rules:` line follows them.

A restart against the same database applies no migration and promotes nothing: the bootstrap promotes the pack's taxonomy and policy only when nothing is current.
A version change reaching a running deployment is `taxonomy load`/`promote` or `threshold-policy load`/`promote` by hand - see `reference-data-changes.md`.

The bootstrap's own record:

```bash
docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT kind, version, action, actor FROM reference_changes ORDER BY occurred_at;"
```

```
       kind       | version | action  |  actor
------------------+---------+---------+--------
 taxonomy         | v1      | load    | worker
 taxonomy         | v1      | promote | worker
 threshold_policy | v1      | load    | worker
 threshold_policy | v1      | promote | worker
(4 rows)
```

---

## What the Worker Does

The worker (`command: ["worker"]`, `restart: unless-stopped`) takes, on each pass, one bounded chunk of the next job with work, rotating through this table so that no backlog starves another job:

| Order | Job | Runs when |
|---|---|---|
| 1 | `ingest` | `invoice_landing` has an unconsumed row |
| 2 | `classify` | an item is pending |
| 3 | `output` | a finished item is unexported, or was reviewed after it was exported |
| 4 | `tier3 run` | an item is `AWAITING_TIER3` - only when a tier-3 model is configured |
| 5 | `review harvest` | a reviewed item is not yet in the training corpus |

Ahead of those, four clock-driven chores: `janitor` every `EINVOICE_WORKER_JANITOR_EVERY` seconds (3600 by default), `metrics fold` every `EINVOICE_WORKER_METRICS_FOLD_EVERY` seconds (60 by default), `backlog snapshot` every `EINVOICE_WORKER_SNAPSHOT_EVERY` seconds (60 by default), and `purge` daily at `EINVOICE_WORKER_PURGE_AT` (`03:30` in the container's local time zone).
`metrics fold` moves the dashboard's metric deltas into its rollup and compacts rollup hours older than 30 days into days; the dashboard's figures are exact whether or not it has run, and the fold only keeps the deltas it has to sum small.
`backlog snapshot` records how many items await tier 3 as a `backlog_snapshot` audit entry, the dashboard's backlog trend; the janitor no longer writes it.
A pass runs a chore that has come due before any job, so a backlog delays it by at most the chunk already in flight; a chore that fails is tried again one `EINVOICE_WORKER_POLL_SECONDS` later.
Each takes its own advisory lock (`worker-janitor`, `worker-metrics-fold`, `worker-backlog-snapshot`, `worker-purge`) without waiting.
For the audited chores, `janitor` and `purge`, that means only one of two replicas runs a due chore, since each reads the other's `command_runs` row under the lock.
The two once-a-minute chores, `metrics fold` and `backlog snapshot`, write no `command_runs` row and are due by each process's own last run, so each replica may run them in the same minute: two folds serialize on the fold's own advisory lock, and a duplicate snapshot is harmless.

**Idle, the worker sleeps `EINVOICE_WORKER_POLL_SECONDS` (300 by default), but an insert into `invoice_landing` wakes it immediately** through a `NOTIFY` trigger.
Nothing else wakes it: a review, or a row corrected by hand, is found on the next poll.

The loop's settings, all shown by `config show` and each overridable by a flag on `einvoice worker`:

- `EINVOICE_WORKER_POLL_SECONDS` - the idle sleep (`--poll-seconds`).
- `EINVOICE_WORKER_JANITOR_EVERY` - seconds between janitor passes (`--janitor-every`).
- `EINVOICE_WORKER_METRICS_FOLD_EVERY` - seconds between metric folds (`--metrics-fold-every`).
- `EINVOICE_WORKER_SNAPSHOT_EVERY` - seconds between backlog snapshots (`--snapshot-every`).
- `EINVOICE_WORKER_PURGE_AT` - the daily purge's `HH:MM` (`--purge-at`).
- `EINVOICE_WORKER_TIER3_CHUNK` - items one tier-3 chunk claims before the other queues get another look (`--tier3-chunk`).
- `EINVOICE_WORKER_OUTPUT_CHUNK` - items one output chunk exports, 5,000 by default (`--output-chunk`); ingest, classify and review harvest take `--limit`.

`einvoice worker --once` runs until every queue is empty and no chore is due, then exits.

### Capping what the worker takes from the host

Uncapped, tier-2 and tier-3 inference uses every core the host has, which is right on a dedicated host and wrong on a shared one.
On a shared host set these in `.env`:

```
EINVOICE_WORKER_CPUS=4
EINVOICE_WORKER_MEMORY=4g
EINVOICE_EMBEDDING_THREADS=4
EINVOICE_TIER3_THREADS=4
```

The first two become the container's `cpus` and `mem_limit`; unset, they read `0`, which Docker takes as no limit.
`EINVOICE_EMBEDDING_THREADS` must match `EINVOICE_WORKER_CPUS`, because onnxruntime sizes its thread pool from the host's core count rather than the container's quota and otherwise contends with itself inside the cap.
`EINVOICE_TIER3_THREADS` is tier 3's own, 8 by default or fewer when the worker may use fewer CPUs; unlike onnxruntime's own choice, that default reads the container's quota, so unset it already stays within the cap, and setting it as above only makes that explicit ([tier3-model.md](tier3-model.md#its-threads) has the measurement behind the default).
A memory limit below what one chunk needs is an out-of-memory kill, not a slowdown.

Apply a change with `docker compose up -d worker` - see "Stopping, Restarting and Recreating".

### Sizing Postgres

The stack's `postgres` service does not run on the image's stock settings.
Stock Postgres has 128 MB of `shared_buffers`, 4 MB of `work_mem` and a 1 GB `max_wal_size`, which on a 15M-line replay served a third of its page reads from outside its buffers, spilled 33 GB of sorts to temporary files and forced 1,150 checkpoints by write volume.
`compose.yaml` passes each size to the server as a `-c` flag read from an `EINVOICE_PG_*` variable, with a default sized for a host that gives Postgres about 8 GB of memory and 8 CPUs:

| Variable | Postgres setting | Default | How `einvoice setup` proposes it |
|---|---|---|---|
| `EINVOICE_PG_SHARED_BUFFERS` | `shared_buffers` | 2GB | a quarter of Postgres's memory, 128MB to 16GB |
| `EINVOICE_PG_EFFECTIVE_CACHE_SIZE` | `effective_cache_size` | 6GB | three quarters of Postgres's memory |
| `EINVOICE_PG_WORK_MEM` | `work_mem` | 32MB | Postgres's memory / 256, 4MB to 64MB |
| `EINVOICE_PG_MAINTENANCE_WORK_MEM` | `maintenance_work_mem` | 512MB | Postgres's memory / 16, 64MB to 2GB |
| `EINVOICE_PG_MAX_WAL_SIZE` | `max_wal_size` | 8GB | fixed; it is disk, not memory |
| `EINVOICE_PG_MIN_WAL_SIZE` | `min_wal_size` | 1GB | fixed |
| `EINVOICE_PG_CHECKPOINT_TIMEOUT` | `checkpoint_timeout` | 15min | fixed |
| `EINVOICE_PG_CHECKPOINT_COMPLETION_TARGET` | `checkpoint_completion_target` | 0.9 | fixed |
| `EINVOICE_PG_WAL_COMPRESSION` | `wal_compression` | lz4 | fixed |
| `EINVOICE_PG_RANDOM_PAGE_COST` | `random_page_cost` | 1.1 | fixed, for an SSD; set 4 on a spinning disk |
| `EINVOICE_PG_MAX_WORKER_PROCESSES` | `max_worker_processes` | 8 | the CPUs, at least 8 |
| `EINVOICE_PG_MAX_PARALLEL_WORKERS` | `max_parallel_workers` | 8 | the CPUs |
| `EINVOICE_PG_MAX_PARALLEL_WORKERS_PER_GATHER` | `max_parallel_workers_per_gather` | 4 | half the CPUs, at most 4 |
| `EINVOICE_PG_MAX_PARALLEL_MAINTENANCE_WORKERS` | `max_parallel_maintenance_workers` | 4 | half the CPUs, at most 4 |

"Postgres's memory" is what the stack leaves it: half of the Docker engine's memory up to 16 GB, and all but 8 GB above that, the rest being the worker's, the dashboard's and the operating system's.
`.env.example` lists every variable commented out at its default, and a `.env` that does not set one keeps the default, so an upgrade with an old `.env` gets the defaults, not stock Postgres.
Two settings are fixed in `compose.yaml` rather than sized: `shared_preload_libraries=pg_stat_statements`, so the server records what each statement costs, and `track_io_timing=on`, so those records include time spent reading.
The service also sets `shm_size: 1g`, because a parallel query's shared memory lives in `/dev/shm`, which Docker otherwise caps at 64 MB.

**What sizing buys, measured.**
On a scratch Postgres 17 container limited to four CPUs, a single classify job over 20,000 to 30,000 sampled lines, stock settings against these defaults, two runs each, alternated, with the live replay's worker using 5 to 12 cores of the same machine throughout:

| History in the database | Stock | Defaults | Buffer hit rate | Sorts spilled to disk |
|---|---:|---:|---|---|
| 200,000 items | 99 to 101 items/s | 91 to 98 items/s | - | - |
| 8.2M items, 7 GB | 81 to 90 items/s | 87 to 93 items/s | 92.7% to 94.9% | 5.8 to 8.7 MB to none |

On that old write path, one commit per item, the sizes were worth a few percent at most, within the noise at small scale, because no buffer size shortens a commit's flush.
Classify now writes once per chunk, and on that path, 200,000 pending items with the same history behind them, sizing gives nothing at 200,000 items (1,304 against 1,311 items/s) and 18% at 8.2M (872 to 1,031 items/s), where the buffer hit rate rises from 89.7% to 98.0% ([performance-and-scaling.md](../performance-and-scaling.md#what-was-built-and-what-it-measured)).
So the sizes pay once the data outgrows stock memory, and they also remove the server's own waste at scale, the spilled sorts and the forced checkpoints the 15M-line replay showed.

**Docker Desktop's virtual machine is the machine being sized.**
On macOS and Windows the containers share the memory Docker Desktop gives its virtual machine, not the host's: 7.75 GB on the 12-core laptop that ran the 15M-line replay, for which `einvoice setup` proposes `shared_buffers` 960MB, `effective_cache_size` 2944MB, `work_mem` 12MB and `maintenance_work_mem` 192MB.
The defaults (2GB of `shared_buffers`) also fit that machine, beside a worker that held 0.7 to 2.9 GB, but leave less for the operating system's file cache; give the virtual machine more memory in Docker Desktop's settings before raising them.
`work_mem` is per sort or hash, per query, so a value far above the proposal multiplies across connections and can exhaust the machine; raise it only for a measured spill.

**A change takes effect only when the postgres container is recreated**, which restarts the server.
Stop the worker first, so no chunk is cut off part-way, and start it again once Postgres is healthy:

```bash
docker compose stop worker
docker compose up -d postgres
docker compose up -d worker
docker compose exec postgres psql -U einvoice -d einvoice -c "SHOW shared_buffers;" -c "SHOW shared_preload_libraries;"
```

**`pg_stat_statements` on a database created before this change.**
A fresh volume creates the extension on its first start, from `deploy/postgres/initdb/pg_stat_statements.sql`, which `compose.yaml` mounts at `/docker-entrypoint-initdb.d/`; Postgres runs that directory only when the data directory is empty.
An existing database needs it created once, as a role allowed to create extensions (the stack's `POSTGRES_USER` is), after the restart above has loaded the library:

```bash
docker compose exec postgres psql -U einvoice -d einvoice -c "CREATE EXTENSION IF NOT EXISTS pg_stat_statements;"
docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT calls, round(total_exec_time) AS ms, left(query, 80) FROM pg_stat_statements ORDER BY total_exec_time DESC LIMIT 10;"
```

No migration creates it, because a migration that needs a privilege the deployment's role may not have would stop the worker from starting; the pipeline runs the same without it.
On an external server the sizes above do nothing: size that server where it runs, and ask its administrator for the extension.

---

## Running a Command by Hand

```bash
docker compose run --rm -e EINVOICE_ACTOR="$(id -un)" -e EINVOICE_TRIGGER=human einvoice taxonomy promote --version v2
```

`.env` sets `EINVOICE_ACTOR=worker` and `EINVOICE_TRIGGER=scheduler`, and a container receives only what `.env` and `-e` give it, so the two `-e` overrides are what make the audit row name the person who ran the command.
Exporting them in the shell does nothing.

| Command | What it does | Concurrency | Lock |
|---|---|---|---|
| `einvoice ingest` | claims unconsumed `invoice_landing` rows into the item store | safe alongside itself and the worker; claims use `FOR UPDATE SKIP LOCKED` | none |
| `einvoice classify` | runs pending items through the cascade | safe as several concurrent workers; waits only on a taxonomy promotion | shared: `taxonomy` |
| `einvoice janitor` | requeues claims abandoned past their staleness window | safe alongside the worker | none |
| `einvoice output` | publishes finished items to `classified_items_output` | safe; overlapping runs may offer the same rows twice, which the upsert absorbs | none |
| `einvoice tier3 run` | drains `AWAITING_TIER3` through the configured tier-3 model or LLM tier | safe alongside the worker; claims are disjoint | none |
| `einvoice review submit` | records a reviewer's category for one `LOW_CONFIDENCE` or `OUT_OF_SCOPE` item, or with `--out-of-scope` rules a `LOW_CONFIDENCE` item out of scope | safe; only an item still awaiting review accepts it | none |
| `einvoice review export` | writes `LOW_CONFIDENCE` lines to an `.xlsx` sheet for review | read-only; locks nothing | none |
| `einvoice review import` | records each decision in a filled sheet, refusing rows one by one | safe; only an item still awaiting review accepts a decision | none |
| `einvoice review harvest` | copies reviewed items into the training corpus | safe; an item already there is a no-op | none |
| `einvoice migrate` | applies schema migrations not yet recorded | exclusive; a second run waits | exclusive: `schema-migration` |
| `einvoice report` | prints the funnel, states, escalation, band outcomes, cache admission, tier-3 backlog, the LLM tier's monthly spend and drift | read-only | none |
| `einvoice config show` | prints the resolved configuration, secrets redacted | touches no database | none |
| `einvoice taxonomy load` | stores a taxonomy version without making it current | safe | none |
| `einvoice taxonomy promote` | makes a loaded version current and invalidates the cache (`--no-cache-invalidation` skips that) | waits for in-flight classify batches to drain | exclusive: `taxonomy` |
| `einvoice threshold-policy load` | stores a policy version without making it current | safe | none |
| `einvoice threshold-policy promote` | makes a loaded policy current; never invalidates the cache | exclusive against other policy promotions only | exclusive: `threshold-policy` |
| `einvoice cache invalidate` | removes cache entries matching a filter | drains in-flight classify batches first | exclusive: `taxonomy` |
| `einvoice purge` | deletes rows past their retention window | the worker's daily chore takes `worker-purge`; a manual run does not | none |

`migrate` and the reference-data load and promote are rarely needed by hand: the worker does all of that on its first start against an empty database.

---

## Ingesting Data

The tax authority's loader writes `invoice_landing`; that loader is outside this codebase, and `ingest` only reads the table.
An `INSERT` is all a loader needs to do: the trigger wakes the worker, which claims the rows.

`ingest` claims unconsumed rows with `FOR UPDATE SKIP LOCKED`, inserts them into `invoice_items`, and stamps `ingested_at`, all in one transaction, so a row is either ingested whole or left for the next pass.
A manual `einvoice ingest [--batch-size N]` behaves identically.

**Landing is append-only; de-duplication happens at ingest.**
`invoice_landing` has no unique constraint, so a re-delivered file lands a second time, which keeps the evidence that it arrived twice.
`invoice_items` is unique on `(invoice_id, line_no)` and ingest inserts with `ON CONFLICT DO NOTHING`, so the second copy is claimed, stamped and absorbed without overwriting the first:

```
claimed 10, inserted 0, duplicates 10
```

To tell a re-delivery from a new batch, compare the two tables:

```bash
docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT (SELECT count(*) FROM invoice_landing) AS landing_rows, (SELECT count(*) FROM invoice_items) AS items;"
```

More landing rows than items means some lines arrived more than once; `duplicates` on the ingest report and the `ingest` rows in `command_runs` say when.
A batch that should be classified again as new items must carry new keys: the demonstration loader's `--invoice-id-prefix` does this for a fixture (`docker compose run --rm demo-loader --input /app/fixtures/demo-landing.jsonl --invoice-id-prefix REPLAY-`).
Items under fresh keys with already-seen descriptions are answered from the cache wherever an earlier answer cleared the new item's band, so a replay mostly reports `final_source = cache`; an answer that cleared no band was never cached and is asked again.

Check that nothing is left unclaimed:

```sql
SELECT count(*) FROM invoice_landing WHERE ingested_at IS NULL;
```

`invoice_items.arrived_at` is the time `ingest` ran, not `invoice_landing.loaded_at`: an arrival-based figure measures when the pipeline took the item, not when the loader delivered it.

`ingest` writes `normalized_description` with `EINVOICE_NORMALIZATION`, the same normalization `classify` keys the cache with; see "Changing the Normalization".

---

## Publishing Results

`output` moves finished items from the pipeline's private `invoice_items` into `classified_items_output`, the table downstream systems read, as an upsert keyed on `(invoice_id, line_no)`.
The worker does this on its own; by hand:

```bash
docker compose run --rm einvoice output --limit 1000
```

```
offered 42, written 42, marked 42
```

It selects every finished item that was never exported, or was exported before a review changed its answer.
The three counts match in the normal case; a divergence is worth investigating.
`--sink` accepts only `postgres`, the default.

---

## The Review Loop

A `LOW_CONFIDENCE` or `OUT_OF_SCOPE` item is the one a person can act on.

```bash
docker compose run --rm -e EINVOICE_ACTOR=maria.reviewer -e EINVOICE_TRIGGER=human \
  einvoice review submit --invoice-id DEMO-004 --line-no 1 \
  --category vehiculos_y_accesorios --note "confirmed against the invoice"
```

```
reviewed DEMO-004/1 as vehiculos_y_accesorios
```

`review submit` checks the category against the current taxonomy and refuses an item that is not awaiting review.
It also refuses when `EINVOICE_ACTOR` was never set at all, but inside a container `.env` always sets it to `worker`, so that check cannot protect you: pass the reviewer's own name with `-e`.

**How a correction reaches output.**
The review is recorded beside the item, not over it: `invoice_items` moves to `REVIEWED` and gains `reviewed_category`, `reviewed_by`, `reviewed_at` and `reviewer_note`, while `final_category` and `final_source` keep what the pipeline concluded.
The worker's `output` job then republishes the item, because it was reviewed after its last export, and the sink composes the published row: `final_source = review`, the reviewer's category, no `final_confidence` (a human verdict has none), and `superseded_category`/`superseded_confidence` carrying the pipeline's accepted answer if there was one.
An item reviewed out of `LOW_CONFIDENCE` or `OUT_OF_SCOPE` had no accepted category, so `superseded_category` stays empty.
A review fires no wake, so on an idle worker it is published on the next poll (within `EINVOICE_WORKER_POLL_SECONDS`); with a backlog it waits behind `ingest` and `classify`.
Run `docker compose run --rm einvoice output` to publish it sooner.

```bash
docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT final_category, final_source, superseded_category, reviewed_by FROM classified_items_output WHERE invoice_id='DEMO-004' AND line_no=1;"
```

**Harvest** copies reviewed items into `reviewed_examples`, the training corpus, as the normalized description and the taxonomy version current at harvest time.
The worker runs it as the last job in its rotation; by hand:

```bash
docker compose run --rm einvoice review harvest --limit 1000
```

```
offered 1, recorded 1, rejected 0
```

A second run offers nothing: "already harvested" is answered against `reviewed_examples` itself.

A reviewer may also correct a row with SQL, setting the same columns `review submit` writes and `state = 'REVIEWED'`; the design accepts this.
So harvest re-validates every category against the taxonomy current at harvest time, and skips a row that fails: it stays `REVIEWED`, unharvested, and is picked up once the row is fixed.
A `rejected` count that never reaches zero means such a row exists:

```sql
SELECT i.invoice_id, i.line_no, i.reviewed_category, i.reviewed_at
FROM invoice_items i
WHERE i.state = 'REVIEWED'
  AND NOT EXISTS (
      SELECT 1 FROM taxonomy_categories c
      JOIN taxonomy_versions v ON v.version = c.version AND v.is_current
      WHERE c.category_id = i.reviewed_category
  );
```

---

## Reviewing Lines

A reviewer working more than a handful of lines decides them in a spreadsheet rather than one `review submit` at a time.
The sheet round-trips through two commands, `review export` and `review import`, and `review harvest` then takes the decisions into the training corpus as above.

**Where the sheets are kept.**
A sheet carries each line's raw description, which is taxpayer text, so it is written only where the operator points it and belongs wherever the tax authority keeps such data.
Never commit one, mail it outside the tax authority, or leave it in a shared or synced folder; delete it once it is imported.
The commands run in a container, which keeps no file after it exits, so mount the host directory the tax authority has set aside for review files, writable by uid 10001, with `-v`:

1. **Export** a batch of the lines awaiting review, highest value first:

   ```bash
   docker compose run --rm -v /srv/einvoice-review:/review \
     einvoice review export --out /review/batch-001.xlsx --limit 500
   ```

   ```
   exported 500 lines awaiting review to /review/batch-001.xlsx
   ```

   `--band` keeps only lines decided under that threshold band, and repeats, for example `--band high --band critical` to put the costliest lines in front of the most senior reviewer.
   Exporting locks nothing: two sheets may hold the same line, and the second import of it is refused.

2. **Fill** the sheet.
   Each row shows the invoice and line, the description, the value and its band, tier 1's answer and confidence, and the LLM tier's `suggestion`.
   The `decision` column is pre-filled with that suggestion and offers the taxonomy's category names as a list, plus `fuera de alcance: no es un bien ni un servicio`.
   Where the LLM abstained, that out-of-scope choice is the one pre-filled.
   Where it gave no readable answer, for a reply it could not parse, a refusal or a rejected request, the decision is left blank.
   A reviewer confirms or changes each decision, may write a note in the `notes` column, and clears the decision of a line they want to leave for later.
   With the fine-tuned tier 3 or none, `suggestion` holds that tier's answer or stays empty.

3. **Import** the filled sheet, under the reviewer's own name:

   ```bash
   docker compose run --rm -v /srv/einvoice-review:/review \
     -e EINVOICE_ACTOR=maria.reviewer -e EINVOICE_TRIGGER=human \
     einvoice review import --file /review/batch-001.xlsx
   ```

   ```
   recorded 498, refused 2
   INV-88213/4: no decision
   INV-90017/1: 'Alimentoss' is not a category in taxonomy v1
   ```

   Each decision passes the checks `review submit` makes, and a refused row names why while the rest are recorded; the command exits 1 when any row was refused.
   Correct a refused row in the sheet and import it again: rows already recorded are refused the second time as `already decided`, and change nothing.
   A category ends the line `REVIEWED`, and the out-of-scope choice ends it `OUT_OF_SCOPE` with the reviewer's decision as its reason, published by the `output` job like any other review.

4. **Harvest** runs in the worker, or by hand with `review harvest` as above.
   It copies reviewed categories into `reviewed_examples`, and never an out-of-scope decision: tier 1 learns categories, and the intake rules carry the common out-of-scope shapes.
   On the consumption corpus the rules were written against, about 28% of distinct lines are not goods or services, so expect the out-of-scope choice to be a large share of what reviewers mark.

---

## Reading the Audit

Three tables record what happened.

**`command_runs`** has one row per command or worker job: `command`, `arguments`, `actor`, `trigger`, `image_tag`, `started_at`, `finished_at`, `exit_status`, `error_message`.

```sql
SELECT id, command, actor, trigger, image_tag, exit_status, started_at, finished_at
FROM command_runs ORDER BY id DESC LIMIT 20;
```

- The worker's own row (`command = 'worker'`) opens at start and closes only when the container stops, so one open `worker` row is what a running worker looks like.
- Jobs the worker runs carry `trigger = 'worker'`; commands run by hand carry whatever `EINVOICE_TRIGGER` resolved to (`scheduler` from `.env.example`, `human` with `-e`).
- An open row for anything other than `worker` is a job that was cut off - a killed container or a lost host. For an open `classify` or `tier3 run`, the janitor requeues the claims it left.
- `config show` never writes a row, by design, and there is no row for the first `migrate`, since `001_initial_schema.sql` creates the table.
- The loader that writes `invoice_landing` is not a pipeline command and leaves no row; the trail starts at `ingest`.

**`audit_entries`** holds one row per event, with a JSON `payload`, keyed by `kind`: `classify_run` and `tier3_run` (counts and cache counters), `export_run`, `review_harvest`, `janitor_run`, `backlog_snapshot` (the tier-3 queue depth, taken by the worker's `backlog snapshot` chore) and `cache_invalidation` (`actor`, `reason`, `rows_removed`, `filter_summary`).

```sql
SELECT occurred_at, payload FROM audit_entries WHERE kind = 'cache_invalidation' ORDER BY id DESC;
```

**`reference_changes`** records every taxonomy and threshold-policy `load` and `promote`, with `kind`, `version`, `action`, `actor` and `occurred_at` - the place to check whether a promotion landed inside a window being investigated.

`purge` writes a fourth, `purge_runs`; see "Purge".

---

## Concurrency

Item claims are disjoint (`FOR UPDATE SKIP LOCKED`), and a `classify` batch keeps the model, policy and taxonomy it started with for its whole run.

**Run more than one worker with `docker compose up -d --scale worker=2`.**
Replicas claim from the same queues and partition the backlog; `janitor` and `purge` still run on one replica at a time, through their advisory locks.

The one operation that must not overlap a `classify` batch is a taxonomy promotion.
`classify` holds the `taxonomy` lock shared; `taxonomy promote` and `cache invalidate` need it exclusively, so they wait for running batches to finish rather than interrupting them.
Past `--lock-timeout` (300 seconds by default) they refuse:

```
could not acquire the 'taxonomy' lock within 300.0s: a classify batch is still in flight and holds it as a shared lock. Retry once it finishes, or raise --lock-timeout.
```

---

## Purge

```bash
docker compose run --rm einvoice purge [--target TARGET] [--chunk N] [--dry-run]
```

The worker runs this daily at `EINVOICE_WORKER_PURGE_AT`; run it by hand only on a stack whose worker is stopped, or to run it sooner.

Targets, always processed in this order: `invoice_landing`, `invoice_items:DONE`, `invoice_items:UNCLASSIFIABLE_NUMERIC`, `invoice_items:OUT_OF_SCOPE`, `invoice_items:LOW_CONFIDENCE`, `invoice_items:FAILED`, `invoice_items:REVIEWED`, `classified_items_output`, `audit_entries`, `command_runs`.
Each has one window, set by its own `EINVOICE_RETENTION_*_DAYS` variable; `config show` lists all ten and where each value came from.
`--chunk` (10000 by default) is rows per transaction, and a smaller chunk means a shorter lock hold on `invoice_items`.
`--dry-run` deletes nothing and writes no `purge_runs` row.

Always dry-run first:

```
purge d428b7c3-d20e-4dee-92c7-733e1949ad49 (dry run)
  invoice_landing                          would delete        1  retained      -  chunks    1
  invoice_items:DONE                   would delete        2  retained      1  chunks    1
  ...
  command_runs                         would delete        1  retained      -  chunks    1
total would delete: 11
```

**An item that still owes a sink an answer is never deleted, however old** - never exported, or reviewed after its last export.
That is what `retained` counts, and it applies only to the `invoice_items:*` targets.

What retention does and does not cover:

- An item's clock starts at `finalized_at`, its first decision: an item deferred to tier 3 is dated from the deferral, not from tier 3's answer.
- `predictions_log` has no window; it is deleted with its item.
- `classification_cache` and `reviewed_examples` both hold taxpayer-derived text and are never purged: the cache has to outlive the items that filled it, and `reviewed_examples` is the training corpus. Purge alone does not bound every copy of invoice text.

Exit status is 0 for any completed run, including one that deletes nothing, and 1 if the `purge_runs` write failed.
Inside the worker, that failure or a target that never drains disables purge for the rest of that process's life; nothing announces it, so check:

```sql
SELECT started_at, exit_status, error_message
FROM command_runs WHERE command = 'purge' AND exit_status <> 0 ORDER BY started_at DESC;
```

An empty result is healthy.
Any row means retention has stopped on that worker until it is restarted, which an operator should do only after reading the error.

What each run did:

```sql
SELECT run_id, target, retention, cutoff, deleted, retained, chunks, occurred_at
FROM purge_runs ORDER BY id DESC;
```

---

## Invalidating the Cache

```bash
docker compose run --rm einvoice cache invalidate --reason "..." \
    [--all | --taxonomy-version V | --source-tier tier1|tier2|tier3|review | --cached-before ISO8601 | --key NORMALIZED ...]
```

Narrowing filters combine with AND: an entry is removed only if it matches every one given.
`--all` together with any narrowing filter is refused.
`--reason` is required and is written to the `cache_invalidation` audit entry with the row count and a summary of the filter.

| Use | When |
|---|---|
| `--source-tier tierN` | tier N's artifact was swapped or misbehaved - see "Swapping a model" |
| `--key` | one description has a wrong answer cached |
| `--taxonomy-version V` | clearing an old version's entries after a promotion run with `--no-cache-invalidation`; `--all` would also remove what the new version has already warmed |
| `--cached-before` | a bad deploy is bounded in time |
| `--all` | every entry is suspect, or reclaiming the dead rows a normalization change left |

**`--key` takes the normalized description, not the invoice text**, and uses it verbatim.
Read it from the item first:

```sql
SELECT normalized_description FROM invoice_items WHERE invoice_id = 'DOC-1' AND line_no = 1;
```

```bash
docker compose run --rm einvoice cache invalidate --key "papel bond tamano carta resma 500 hojas" \
    --reason "wrong tier-1 answer for this line"
```

```
invalidated 1 cache entries (keys=1 explicit)
```

---

## Swapping a model

**There are four mandatory cache invalidations: a taxonomy promotion, a tier-1 model swap, a tier-2 index swap, and a tier-3 model swap.**
Only the taxonomy promotion performs its own.
The three artifact swaps are the operator's to run, and nothing does it for you.
A normalization change is not one of them: cache entries are keyed by the normalization's fingerprint as well as the description, so a different normalization never reads the old entries.

Why the swap needs it: the cache is keyed by normalized description, and admission checks only confidence against the asking item's band and the context fingerprint, both of which an old entry still satisfies.
Skip the invalidation and the pipeline serves the previous model's answers - or the placeholder's, when moving off `StubClassifier` - for the large share of traffic the cache carries, reported as ordinary cache hits.
The only trace is a `tierN_model_version` that never ran on those rows.

The procedure, for tier N:

1. Stop the worker, so the old model writes no entry after the invalidation:

   ```bash
   docker compose stop worker
   ```

2. Invalidate that tier's entries, and only that tier's:

   ```bash
   docker compose run --rm einvoice cache invalidate --source-tier tier1 --reason "tier 1 swapped to <new version>"
   ```

   ```
   invalidated 4 cache entries (source_tier=tier1)
   ```

   Use `tier2` or `tier3` for those swaps; each swap is its own command with its own reason.
   With the LLM tier configured, a tier-1 swap also needs `--source-tier tier3`, because every cached LLM answer carries tier 1's confidence; and changing the LLM's model, effort, lines per request, excerpts or rule is a tier-3 swap.
   A count of zero is correct on a cache that tier never won admission in.

3. Edit the model line in `.env`: `EINVOICE_TIER1_MODEL`, `EINVOICE_TIER2_INDEX` (with `EINVOICE_EMBEDDING_MODEL` if the index was built against a different one), `EINVOICE_TIER3_MODEL`, or the `EINVOICE_TIER3_LLM_*` line that changed.

4. Recreate the worker, which is what makes it read `.env`:

   ```bash
   docker compose up -d worker
   ```

   `docker compose restart worker` does not re-read `.env`; it restarts the existing container with the environment it was created with.

5. Confirm the new artifact loaded: `docker compose logs worker` prints `tier N: <name> <version>` from the new manifest.

Each tier's run-book covers building the artifact and checking it before the swap: `tier1-model-bundle.md`, `tier2-semantic-index.md`, `tier3-model.md`.
A manual `docker compose run` creates a new container each time, so it uses the edited `.env` as soon as step 3 is done.

---

## Changing the Normalization

`EINVOICE_NORMALIZATION` names the cache-key normalization.
Entries are keyed by the normalization's behaviour fingerprint, so after a change the cache starts cold for the new one and never serves an entry the old one wrote.
The old entries remain as dead rows; `cache invalidate --all` reclaims the space, as housekeeping rather than a correctness step.

`ingest` writes `normalized_description` and `classify` keys the cache, and the worker resolves the normalization once for both.
Change it the same way as a model: stop the worker, edit `.env`, `docker compose up -d worker`.
Do not run a manual `ingest` or `classify` in between, since a new container already reads the new value while items ingested earlier carry the old one.

Switching to `canonical-v1` also needs rebuilt artifacts; follow [`reference-data-changes.md`](reference-data-changes.md#switching-to-the-canonical-normalization).

---

## Stopping, Restarting and Recreating

```bash
docker compose stop worker
```

Sends `SIGTERM` and waits `stop_grace_period` (120 seconds) before killing the container, enough for an in-flight chunk to finish; an idle worker exits within seconds.
A clean stop closes the worker's `command_runs` row with exit status 0.
A kill past the grace period leaves its claims in a processing state, which the next janitor pass requeues, and leaves the worker's row open.

| Command | Re-reads `.env` | Use for |
|---|---|---|
| `docker compose up -d worker` | yes, recreating the container if its configuration changed | any `.env` change: a model line, the normalization, a poll interval, a retention window, the CPU cap |
| `docker compose restart worker` | no | restarting the same configuration, for example after a tripped purge alarm |

Both re-run the migration and bootstrap check on the way up, which is a no-op against a current database.

---

## Cold-Start Warm-Up

`warmup` and `backfill` are not built, and are not planned: they were descoped by decision.
What fills the cache instead is replaying history: land historical rows into `invoice_landing` with the worker running, optionally with no tier-3 model configured so tier 3 does not see the historical volume.

**This is not a side channel.**
Historical rows become real `invoice_items`, enter the same retention windows, and are published by `output` downstream exactly like live traffic.
`EINVOICE_CACHE_MODE=write_only` changes only whether cached answers are served, not whether items are created and published.
Ingest is resumable through `ingested_at`, so an interrupted load can be re-run without duplicating what was consumed.

---

## Platform Invocation Appendix

| | On-premise (this repository) | Azure Container Apps | Kubernetes |
|---|---|---|---|
| The long-running worker | the `worker` service, `docker compose up -d` | a Container App running the `einvoice` image with `command: ["worker"]`, minimum replicas 1 | a `Deployment` running the image with `command: ["worker"]` |
| A manual command | `docker compose run --rm einvoice <command>` | a Container Apps Job with the command as an override | a `Job` per command, same image and override |

Only the on-premise column is exercised by this repository, and no infrastructure-as-code for either cloud path ships here; the other two are a reference.

---

## Diagnosing a Connection Failure

Every connection is preflighted, so a bad `EINVOICE_DSN` fails at once with the database's own cause, password scrubbed.
Under the worker it shows as `restarting` in `docker compose ps` and the same message repeating in `docker compose logs worker`.

| Message contains | Cause |
|---|---|
| `no database configured: pass a dsn or set EINVOICE_DSN` | neither `--dsn` nor `EINVOICE_DSN` is set |
| `connection timeout expired` | nothing answers at that address |
| `Connection refused` | the host answers but nothing listens; inside a container this is usually a DSN naming `localhost` instead of `postgres` |
| `password authentication failed for user "einvoice"` | the password does not match what the server accepts - a wrong password, a rotated one, or a stale volume |
| `database "..." does not exist` | the server is reached but the database name is wrong |

On a dual-stack host a trailing `Multiple connection attempts failed` block may follow; the first cause named is the one to act on.

**A stale volume and a wrong password look identical.**
Postgres reads `POSTGRES_PASSWORD` only when it initializes an empty data directory, and the volume name `einvoice_pgdata` is fixed, so a volume survives `docker compose down` and keeps the password it was created with.
Editing `.env` afterwards changes what `EINVOICE_DSN` sends, not what the server accepts.

To rotate the password:

- On a stack with nothing worth keeping, `docker compose down -v` deletes the volume, and the next `up -d` initializes with the new password. This deletes the database.
- On a stack holding data, change it on the running server, then update `POSTGRES_PASSWORD` and `EINVOICE_DSN` in `.env` and run `docker compose up -d`:

  ```bash
  docker compose exec postgres psql -U einvoice -d einvoice -c "ALTER ROLE einvoice WITH PASSWORD 'the-new-password'"
  ```

---

## Troubleshooting

**Stalled claims.**

```sql
SELECT invoice_id, line_no, state, processing_started_at, retry_count
FROM invoice_items
WHERE state IN ('PROCESSING', 'TIER3_PROCESSING')
  AND processing_started_at < now() - interval '5 minutes'
ORDER BY processing_started_at;
```

Empty is healthy.
The janitor requeues a claim older than `--tier12-after-seconds` or `--tier3-after-seconds` to `PENDING`, or to `FAILED` once `--max-retries` is spent; a claim still listed after the janitor's next due pass is the problem.

**Two kinds of `FAILED`.**

```sql
SELECT invoice_id, line_no, error_message, retry_count, finalized_at
FROM invoice_items WHERE state = 'FAILED' ORDER BY finalized_at DESC NULLS LAST LIMIT 20;
```

`error_message` and `finalized_at` both set: a classifier raised on this item.
Both `NULL`: the janitor exhausted its retries on a claim that kept stalling, which points at a worker dying or timing out on this item.

**A killed `migrate`.**
Each migration applies in its own transaction with its ledger row, and its lock is released with the connection, so run `migrate` again (or restart the worker); there is nothing to clean up.

| Symptom | Cause | Fix |
|---|---|---|
| `worker` is `unhealthy` | the heartbeat has not been touched for ten minutes; the loop is wedged | read `docker compose logs worker`, then `docker compose restart worker` |
| `worker` is `restarting` | its start refused, usually a connection failure or a model line naming missing weights | the last lines of `docker compose logs worker`; see "Diagnosing a Connection Failure" and "Choosing what each tier runs" |
| `AWAITING_TIER3` only grows | no tier-3 model is configured | configure one per "Swapping a model", or accept the backlog |
| a `rejected` harvest count never falls | a `REVIEWED` item has a category no current taxonomy has | the query in "The Review Loop" |
| a `worker` row left open after a reboot | the container was killed rather than stopped | nothing; a new row opens on the next start |
| a promotion or invalidation refuses its lock | a classify batch holds it | wait, or raise `--lock-timeout` |
| a reviewed item is not in `classified_items_output` yet | output waits for the next idle poll, or behind a backlog | `docker compose run --rm einvoice output` |
| the stack will not start, `POSTGRES_PASSWORD` error | it is unset in `.env` | set it |
