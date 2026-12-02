# Walkthrough: run the pipeline on one machine

This runs the whole pipeline once, from a clean clone, on ten demonstration invoice lines, and shows what it decided for each and why.
It takes a few minutes, most of them the first image build.

The stack is the production one, but the setup here is not: it uses a throwaway password and puts demonstration rows into the tables real data would occupy.
[`container-deployment.md`](container-deployment.md) is the real install.

## What you need

- Docker with the `docker compose` plugin.
- This repository, with your shell at its root.
- Optionally, trained model weights under `models/`.

The repository commits each model's manifest but not its weights, so a fresh clone runs every tier on the placeholder classifier: every line is still routed the same way, only the confidences and categories differ from the ones below.
The output on this page was captured with the tier-1 bundle `svc-cal-80000-20260928-2bf0ee33` and the tier-2 index `minilm-500` in place, and no tier-3 model.

**Run it on a machine with no other deployment of this stack.**
`compose.yaml` gives the database volume and the network fixed names, `einvoice_pgdata` and `einvoice_net`, so a second checkout on the same host reaches the first one's database, and resetting it deletes that database.

## Run it

```bash
cp .env.example .env
deploy/demo/walkthrough.sh
```

The script does the following, echoing each command as it runs it:

1. Replaces the `CHANGE_ME` password in `.env` with a throwaway one, unless `.env` already exists; set `WALKTHROUGH_PASSWORD` to choose it.
2. Turns on each model line in `.env` whose weights are on disk and leaves the others commented out, because the worker refuses to start against a model directory with no weights.
3. Builds the `einvoice` image and starts Postgres and the worker with `docker compose up -d`.
4. Waits for the worker to report healthy.
   On its first start against an empty database it applies the migrations and promotes the taxonomy and threshold policy the country pack ships, `v1` of each.
5. Lands `profiles/example/fixtures/demo-landing.jsonl` into `invoice_landing`, as the tax authority's own loader would, using `deploy/demo/load_landing.py`.
6. Waits until the worker has ingested and classified every line, then prints the results table and `einvoice report`.

To choose the password, pack and policy yourself, run `python -m einvoice setup` in place of the `cp` line (see [container-deployment.md](container-deployment.md#writing-env-with-einvoice-setup)).
The script keeps an existing `.env`, and leaves alone a model line setup cleared, which it writes as `# NAME=` with no path, so it turns on only the models setup chose.

Nothing in it runs `ingest`, `classify` or `output` by hand.
The insert into `invoice_landing` wakes the worker, which runs every job itself, taking turns between them.

The script prints the configuration the worker resolved, with each value's source:

```bash
docker compose run --rm einvoice config show
```

```
EINVOICE_POLICY                                 /app/profiles/example/thresholds/v1.yaml  [country pack]
EINVOICE_TIER1_MODEL                            /models/tier1/svc-cal-80000-20260928-2bf0ee33  [environment]
EINVOICE_TIER2_INDEX                            /models/tier2/minilm-500  [environment]
EINVOICE_TIER3_MODEL                            (unset)  [unset]
EINVOICE_INTAKE_RULES                           (unset)  [unset]
EINVOICE_NORMALIZATION                          conservative  [environment]
```

That is an excerpt; the full listing also covers the database, retention, drift and worker settings.

## Read the result

```
invoice_id | line_no | line_value | currency |   band   | tau1 | tier1_conf |   final_source   |              category              |         state
------------+---------+------------+----------+----------+------+------------+------------------+------------------------------------+------------------------
 DEMO-001   |       1 |    1200.00 | XTS      | low      | 0.55 |     0.8169 | tier1            | alimentos                          | DONE
 DEMO-001   |       2 |    1450.00 | XTS      | low      | 0.55 |            | cache            | alimentos                          | DONE
 DEMO-002   |       1 |   45000.00 | XTS      | standard |  0.7 |     0.7760 | tier1            | servicios_de_construccion          | DONE
 DEMO-002   |       2 |    8500.00 | XTS      | standard |  0.7 |            | numeric_fallback |                                    | UNCLASSIFIABLE_NUMERIC
 DEMO-003   |       1 |  250000.00 | XTS      | high     | 0.85 |     0.5670 |                  |                                    | AWAITING_TIER3
 DEMO-003   |       2 |  320000.00 | XTS      | high     | 0.85 |     0.0818 |                  |                                    | AWAITING_TIER3
 DEMO-004   |       1 | 2500000.00 | XTS      | critical |  0.9 |     0.2725 |                  |                                    | AWAITING_TIER3
 DEMO-004   |       2 |            | XTS      | standard |  0.7 |     0.8421 | tier1            | servicios_financieros_y_de_seguros | DONE
 DEMO-005   |       1 |    1500.00 | USD      | standard |  0.7 |     0.7210 | tier1            | informacion_y_telecomunicaciones   | DONE
 DEMO-005   |       2 |     850.00 | XTS      | low      | 0.55 |     0.8194 | tier1            | materiales_y_productos_de_papel    | DONE
(10 rows)
```

Each line's value picks a **band**, and the band sets how confident a tier must be before its answer is accepted (`tau1` for tier 1).
The bands in `profiles/example/thresholds/v1.yaml` are illustrative, not calibrated: `low` below 5,000 XTS, the currency code reserved for testing, `standard` to 100,000, `high` to 1,000,000, and `critical` above.

- **A higher value demands more confidence.**
  `DEMO-002/1` is accepted at 0.776 because its band asks for 0.70.
  `DEMO-003/1` scores 0.567 in the `high` band, which asks for 0.85, so tier 1 passes it on.
- **A line with no usable value falls into the policy's `unknown_value_band`, `standard`.**
  `DEMO-004/2` has no `line_value`, and `DEMO-005/1` is priced in USD while the policy is denominated in XTS.
- **A description that is only digits is never sent to a model.**
  `DEMO-002/2` reads `1234567`, so it ends `UNCLASSIFIABLE_NUMERIC` with no tier consulted.
- **A repeated description is answered from the cache.**
  `DEMO-001`'s two lines differ only in case and spacing, so they share one cache key: one was classified by tier 1 and the other was served that answer.
  Which of the two goes first can differ between runs.
  The cache admits an entry only if it is strong enough for the asking line's band, so a cheap line's answer is never served to an expensive one.
- **Lines no tier accepts wait for tier 3.**
  The three `AWAITING_TIER3` lines went through tier 1 and tier 2 without clearing their band.
  With a tier-3 model configured the worker drains that queue itself, and a line tier 3 cannot accept either ends `LOW_CONFIDENCE`, for a reviewer.
  With none configured they stay where they are.

The worker then publishes every line that reached a final state to `classified_items_output`, with its category, confidence, band and the version of every model and policy that produced it.
The three lines waiting for tier 3 are not published until they leave that state.

The script ends with the run's summary:

```bash
docker compose run --rm einvoice report
```

```
by final source (share of items that reached one)
  tier1                           5   71.4%
  cache                           1   14.3%
  numeric_fallback                1   14.3%
by state
  DONE                            6
  AWAITING_TIER3                  3
  UNCLASSIFIABLE_NUMERIC          1
tier escalation
  tier1                           3 of 8         37.5%
  tier2                           3 of 3        100.0%
by threshold band
  critical     AWAITING_TIER3                  1
  high         AWAITING_TIER3                  2
  low          DONE                            3
  standard     DONE                            3
  standard     UNCLASSIFIABLE_NUMERIC          1
cache
  lookups 9, hits 1, admitted 1 (11.1%)
  rejected: 0 too weak for the band, 0 on context
tier 3 backlog
  2026-11-12 19:00         0
drift (the last 7 days against the 4 weeks before, whatever the window)
  Category mix         not measured  needs 5,000 items in each window; has 6 this week and 0 before
  Tier 1 confidence    not measured  needs 5,000 items in each window; has 8 this week and 0 before
  Tier 2 confidence    not measured  needs 5,000 items in each window; has 3 this week and 0 before
  Tier 1 escalation    not measured  needs 5,000 items in each window; has 8 this week and 0 before
```

## Look at it on the dashboard

The dashboard reads the same numbers through a read-only database role.
It ships with no authentication, so read the bounds in [`dashboard.md`](dashboard.md) before starting it; that run-book has the three steps.

## Reset

```bash
deploy/demo/walkthrough.sh reset
```

This runs `docker compose --profile dashboard --profile ops --profile demo down -v`, which deletes the `einvoice_pgdata` volume and the database in it.
It asks you to type `destroy` first, and anything else aborts.

## Where to go next

- [`container-deployment.md`](container-deployment.md): installing the stack for real, delivering a file twice, replaying, swapping a model, correcting a line by hand, and reading the audit trail.
- [`reference-data-changes.md`](reference-data-changes.md): changing the taxonomy or the thresholds, and turning on the intake rules and the canonical normalization.
- [`tier1-model-bundle.md`](tier1-model-bundle.md), [`tier2-semantic-index.md`](tier2-semantic-index.md) and [`tier3-model.md`](tier3-model.md): building the models this page ran without.
