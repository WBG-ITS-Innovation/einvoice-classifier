# Replay Pilot

Replay an extract of real invoice lines through the normal path, `invoice_landing` to `classified_items_output`, with two worker replicas on one database.
It validates the pipeline end to end, exercises the claim semantics under concurrency, fills the cache the way history would, and reads the share of items the cache serves.
Nothing here is a side channel: replayed lines become ordinary items, published like live traffic, so run it on a stack whose output nobody downstream consumes yet.

Record a first replay's figures beside the deployment's own records: they are the reference for what a later run of this shape should look like.

## What the extract should carry

One file of lines, CSV or JSONL, with:

| Field | Needed | What it changes |
|---|---|---|
| a description | yes | everything |
| an invoice id and a line number | yes | `(invoice_id, line_no)` is the item's key, so each line needs its own pair |
| the line amount in the policy's currency | for the value bands | without it every line resolves to the policy's `unknown_value_band` and no band measurement is possible |
| the date | no | lets a month be split into days for a daily-cycle rehearsal |
| an occurrence count | no | weights the cache share by how often each line occurs |

An extract of distinct lines with no counts can only give a floor for the cache share: a line that occurs a thousand times in a month is replayed once.

## Preconditions

- The stack is configured as it will run, models included: [reference-data-changes.md](reference-data-changes.md) "Switching to the canonical normalization" for the canonical form, the intake rules and the policy that goes with the two artifacts.
- The threshold policy those artifacts were measured with is loaded and promoted; on a first start the worker promotes the one `EINVOICE_POLICY` names when nothing is current.
- The database has room: a drained item takes about 2.2 KB across its tables, so one million lines need about 2.2 GB, and a small run more per line, since fixed overhead weighs more (2.8 KB at 100,000 lines).
- On a host already running another stack, give this one its own `COMPOSE_PROJECT_NAME`, an override file renaming the `einvoice_pgdata` volume and the `einvoice_net` network, and its own `EINVOICE_IMAGE_TAG`: `compose.yaml` fixes those names, so without the override the second stack attaches to the first one's database.

## Run it

1. Start Postgres and two worker replicas:

   ```bash
   docker compose up -d --scale worker=2
   ```

   Each replica migrates under a lock and claims from the same queues; `janitor` and `purge` run on one replica at a time through their advisory locks ([container-deployment.md](container-deployment.md) "Concurrency").

2. Land the extract in `invoice_landing`.
   The demonstration loader stands in for the tax authority's own delivery and reads the same file formats `classify-batch` does; name the extract's columns with its flags and mount the file into the `demo-loader` service:

   ```bash
   docker compose run --rm demo-loader --input /replay/extract.csv \
       --invoice-id-column <column> --line-no-column <column> \
       --description-column <column> --value-column <column>
   ```

   The loader lands a file in one transaction, so split a large extract into parts of a few hundred thousand lines and land them in turn; the worker starts on each part as soon as it commits.
   A part landed twice is absorbed at ingest (`duplicates` on the ingest report), so a failed load is simply landed again.

3. Watch it drain.
   It is done when `invoice_landing` has no unconsumed row, every landed line is an item, no item is `PENDING`, `PROCESSING`, `AWAITING_TIER3` or `TIER3_PROCESSING`, and every item is in `classified_items_output`:

   ```bash
   docker compose run --rm einvoice report
   ```

## Read the results

Read every figure over the whole run: `einvoice report` with no `--since-hours`.

- **Exactly once.** Landed rows, items and published rows agree, and no `(invoice_id, line_no)` repeats:

  ```sql
  SELECT (SELECT count(*) FROM invoice_landing) AS landed,
         (SELECT count(*) FROM invoice_items) AS items,
         (SELECT count(*) FROM classified_items_output) AS published;
  ```

- **Nothing stuck, and the failures.** The report's `by state` lists no in-flight state once drained; its `FAILED` count is the number to explain, from `recent_failures` on the dashboard or the items' `error` column.
- **Both replicas worked, and never on the same item.** `docker stats` shows both containers busy while the backlog drains.
  No row records which replica classified an item, and `predictions_log` is unique on item, tier and attempt, so a duplicate there would have been refused rather than counted.
  What proves the claims partitioned the work is that the passes' own counts add up: every `classify_run` and `tier3_run` audit entry records how many items it processed, and an item two replicas both classified would be counted twice.

  ```sql
  SELECT kind, sum((payload->>'processed')::int) AS processed
    FROM audit_entries WHERE kind IN ('classify_run', 'tier3_run') GROUP BY kind;
  SELECT count(*) AS items,
         count(*) FILTER (WHERE id IN (SELECT item_id FROM predictions_log WHERE tier = 'tier3')) AS reached_tier3,
         count(*) FILTER (WHERE retry_count > 0) AS retried
    FROM invoice_items;
  ```

  With no retries, `classify_run`'s sum equals the items, since a pass counts the lines its prelude settles as well, and `tier3_run`'s equals `reached_tier3`.
- **The escalation mix**, from the report's `tier escalation` and `by threshold band` sections.
- **The tier-3 drain.** Read it from `invoice_items` (`SELECT state, count(*) FROM invoice_items GROUP BY 1`), which counts every state exactly; the dashboard's backlog chart is built from the worker's backlog snapshots, one per `EINVOICE_WORKER_SNAPSHOT_EVERY`, which the worker takes during a drain as well.
  With line values, the highest-value lines leave the queue first, which the `tier3 run` rows' `by_state` and the items' finish times show band by band.
- **The cache share.** The report's `cache` line, `admitted` over `lookups`, is the share of items the cache served.
  Counted over a replay of distinct lines it is a floor, for the reason above.
- **A sample for the domain experts.** `einvoice review export --out review.xlsx --limit 500` writes a sheet of lines awaiting review; a stratified sample of finished lines is read straight from `classified_items_output`.

## With line values

Measure the distribution of `line_value` per band from `invoice_items`, and read where the band boundaries fall against it with [reference-data-changes.md](reference-data-changes.md) "Retuning the Threshold Bands".
Compare the escalation the bands give with one global strict threshold over the same lines; whether banding lowers total escalation is the hypothesis the design states and this run tests.
Where the boundaries fall stays the tax authority's decision.

## Afterwards

Check the setup and daily-operation sections of [container-deployment.md](container-deployment.md) against what the run needed, and correct either.
To run again on the same database, land the extract under fresh keys (`--invoice-id-prefix`), which replays it against a warm cache; to start clean, remove the stack's volume, which deletes the database.
