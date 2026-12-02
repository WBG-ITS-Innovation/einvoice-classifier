# Reference-Data Changes

This run-book covers the three procedures an operator performs when the pipeline's reference data changes: migrating the taxonomy, retuning the threshold bands, and retraining a model.
A fourth, switching the deployment onto the canonical normalization, closes it, because it changes every tier's artifact and the policy together.
The three share an audience, a cadence, and a mechanic - load a new version, promote it under an advisory lock, understand what the cache does in response, get the file into a deployed image, and know what a rollback actually is.
Together they close most of the engagement's acceptance criterion 5.

Read [container-deployment.md](container-deployment.md) first if you have not stood up a stack: it covers the worker's round-robin loop and the daily command surface this run-book builds on.

---

## Getting a New Reference File Into a Deployed Stack

Read this section before either of the next two.
Both later procedures produce a new file - `profiles/example/taxonomy/v2.yaml` or `profiles/example/thresholds/v2.yaml` in the examples below - and neither promotion command can act on a file the running container cannot open.

**The taxonomy and threshold-policy files live in the country pack, and the `Dockerfile` copies the pack at build time.**
`COPY profiles/ ./profiles/` runs once, when the image is built, and nothing in the running container's filesystem changes after that.
`COPY taxonomy/` and `COPY thresholds/` copy the schema code that loads and validates those files, not the files themselves.
A new file added under the pack's directory in the repository checkout has no effect on an already-built image.

**`compose.yaml`'s `worker` and `einvoice` services mount only `./models` (read-only) and, for `einvoice`, the read-only mount of the pack's `fixtures/` for the smoke test.**
Neither mounts the pack's `taxonomy/` or `thresholds/`, so the taxonomy and threshold-policy files a running container reads are whatever `COPY profiles/ ./profiles/` baked into the image at build time.
`EINVOICE_TAXONOMY`, `EINVOICE_POLICY` and `EINVOICE_COUNTRY_PACK` choose among the files the image already holds; none of them adds a file.

**A new taxonomy or threshold-policy file therefore reaches a deployed stack in exactly two ways:**

1. **An image rebuild.**
   This is the ordinary path, since nothing else changes what a running container's own filesystem holds.
2. **A one-off bind mount that bypasses the image entirely.**
   This mounts the new file directly into a container started by hand for one invocation, skipping whatever image tag the worker is actually running.
   Treat it as a stopgap for staging or a single diagnostic run, never as a substitute for rebuilding what the worker actually runs.

### Rebuilding

```bash
git add profiles/example/taxonomy/v2.yaml    # or profiles/example/thresholds/v2.yaml
git commit -m "..."

docker build --build-arg IMAGE_TAG=einvoice:1.3.0 -t einvoice:1.3.0 .
```

The `IMAGE_TAG` build argument is what the image stamps into its own `EINVOICE_IMAGE_TAG`, which every audited command run records - so tag it something that names what changed, not `latest`.

Set `EINVOICE_IMAGE_TAG=einvoice:1.3.0` in `.env`, then bring the new image into the running stack:

```bash
docker compose build
docker compose up -d
```

`docker compose up -d` recreates `worker` against the newly built image because its `image:` reference (`${EINVOICE_IMAGE_TAG:-einvoice:dev}`) now names a different tag - a bare `docker compose restart worker` is not enough here, since restart reuses the container's already-resolved image rather than reading `.env` for a new one.
Leaving `EINVOICE_IMAGE_TAG` pointed at the old tag is not a no-op: the file the old image carries is still the old taxonomy or policy, so the worker classifies (and promotes) against reference data that looks unchanged from where it is concerned, even though the repository has moved on.

### Bypassing the image for a one-off

Mounting a single file over a path that already exists inside a directory the image built works without rebuilding anything, because Docker's bind mount replaces one file, not the whole directory:

```bash
docker compose run --rm \
    --volume "$PWD/profiles/example/taxonomy/v2.yaml:/app/profiles/example/taxonomy/v2.yaml:ro" \
    einvoice taxonomy load --file profiles/example/taxonomy/v2.yaml
```

This still runs through `.env`, so `EINVOICE_ACTOR`/`EINVOICE_TRIGGER` there apply unless overridden on the command line the way "Running a Command by Hand" in [container-deployment.md](container-deployment.md) describes.
It gets the file in front of `taxonomy load` for this one invocation and nothing more - it does not change what the running `worker` container's own filesystem holds, so a rebuild is still the only way to make the change durable.

---

## Migrating the Taxonomy

**Scope: this is the manual procedure over the commands that exist today.**
`taxonomy migrate` and `taxonomy rollback` - the orchestrated, resumable, nine-step CLI the design's operational section describes - are not built, and are descoped by decision.
This manual procedure is the way to migrate a taxonomy: the same drain-then-promote-then-invalidate machinery that command would have orchestrated, run by hand, one step at a time.

**The worker's own bootstrap promotes a version only against an empty database, so it is not a substitute for the steps below.**
`einvoice/bootstrap.py::ensure_reference_data` promotes the taxonomy this image ships the first time it finds no current version at all - a brand-new deployment - and does nothing on every start after that, current or not.
A running deployment's taxonomy always changes through the load-then-promote sequence below, never through a worker restart.

**A promotion's effect on the running system is not instant everywhere at once.**
`review submit` and `review harvest` both read the current taxonomy from the database on every call, through `ReferenceStore.current_taxonomy()`, so a promotion reaches them the moment it commits.
The cascade does not: the worker labels against whichever taxonomy YAML `EINVOICE_TAXONOMY` names, falling back to the one the country pack's `pack.yaml` names, read once when the worker starts and held for its whole run.
So a promotion changes what a human review is checked against immediately, and changes what the cascade itself predicts into only once `EINVOICE_TAXONOMY` names the new file and the worker has been recreated against an image carrying it - see "Getting a New Reference File Into a Deployed Stack" above for what has to happen first for that file to even be there.

**The threshold policy is bound exactly the same way, and needs the same two changes.**
`worker_command` loads the YAML `EINVOICE_POLICY` names (the pack's `thresholds` file when unset) once at start and hands that object to every classify chunk for the life of the process.
Promoting a policy version changes what the reference store reports as current and changes nothing about the bars the running worker holds items to.
A new policy reaches the cascade only once `EINVOICE_POLICY` in `.env` names its file and the worker is recreated with `docker compose up -d worker`.
**`docker compose restart worker` is not enough**: restart reuses the container's existing environment and never re-reads `.env`, so the worker comes back on the old file.

### Steps that exist

1. **Author the new version.**

   ```bash
   python -m taxonomy.build_yaml <workbook.xlsx> --sheet <sheet> --output profiles/example/taxonomy/v2.yaml --version v2
   ```

   The source workbook is gitignored and supplied on the command line, never hardcoded - see `taxonomy/AGENTS.md` for the three conventions the taxonomy follows (slugified ids, `source_code` for traceability, and no segment codes in the taxonomy itself).

2. **Get `profiles/example/taxonomy/v2.yaml` into the deployed stack** - rebuild, set `EINVOICE_IMAGE_TAG` and `docker compose up -d`, per the section above.
   Leave `EINVOICE_TAXONOMY` naming `v1` for now; the worker moves to `v2` in step 7.

3. **Load it, without promoting it:**

   ```bash
   docker compose run --rm einvoice taxonomy load --file profiles/example/taxonomy/v2.yaml
   ```

   **A loaded version is immutable.**
   `PostgresReferenceStore.load_taxonomy` inserts into `taxonomy_versions` under that version's primary key, and a second `load` of the same version name raises `VersionExists`, which the CLI reports as: `taxonomy version 'v2' already loaded; past predictions reference it, so its contents must not change`.
   Editing `v2.yaml` after loading it and reloading is refused for exactly this reason.
   Every retune, however small, needs a new version name.

4. **Verify it is staged, and that `v1` is still current:**

   ```sql
   SELECT version, is_current FROM taxonomy_versions ORDER BY version;
   --  v1 | t
   --  v2 | f
   ```

   `load` never changes `is_current`.
   Nothing in the pipeline reads `v2` until the next step runs.

5. **Promote it:**

   ```bash
   docker compose run --rm einvoice taxonomy promote --version v2
   ```

   This does three things in order: it takes the `taxonomy` advisory lock exclusively, which drains whatever `classify` batches are already in flight rather than interrupting them (see "Concurrency" in [container-deployment.md](container-deployment.md)); it invalidates the entire cache; and it flips `is_current` from `v1` to `v2`.
   It prints the count it removed: `promoted taxonomy v2; cache entries removed: N`.

   **The invalidation runs before the promotion, not after.**
   The cache and the reference store are separate adapters with no shared transaction, so one of them has to go first.
   An invalidation that fails after a successful promotion would leave old-label-space cache entries being served under the new taxonomy - wrong answers that look cached and correct.
   A promotion that fails after a successful invalidation costs only a cold cache, which is safe, just slower until it warms back up.
   That is the direction this is deliberately ordered to fail in.

   **`--no-cache-invalidation` skips the invalidation, and this is nearly always the wrong flag to pass.**
   Its entire effect is to leave every entry computed under `v1`'s label space reachable under `v2` - the exact failure mode the default ordering above exists to prevent, chosen on purpose instead of by a failure.
   The one legitimate use is a deliberate cache-warming exercise, where the operator is about to run a targeted `einvoice cache invalidate --taxonomy-version v1 --reason "..."` immediately afterward to remove only the stale entries while leaving whatever has already been recomputed and warmed under `v2` alone (see "Invalidating the Cache" in [container-deployment.md](container-deployment.md)).
   Passing it and then not following up leaves stale answers live indefinitely.

6. **Verify:**

   ```sql
   SELECT version, is_current FROM taxonomy_versions ORDER BY version;
   --  v1 | f
   --  v2 | t
   ```

7. **Move the worker onto it.**
   Set `EINVOICE_TAXONOMY=profiles/example/taxonomy/v2.yaml` in `.env` (or name the file in the pack's `pack.yaml` and rebuild), then:

   ```bash
   docker compose up -d worker
   ```

   Until this step the worker keeps classifying into `v1`'s label space while the database reports `v2` as current.

### Rollback

```bash
docker compose run --rm einvoice taxonomy promote --version v1
```

`v1`'s rows were never deleted - there is no delete path on `PostgresReferenceStore` at all - so `promote_taxonomy` finds `v1` in `taxonomy_versions` exactly as it did the first time, flips `is_current` back, and invalidates the cache again (now clearing out whatever was computed under `v2`).
Point `EINVOICE_TAXONOMY` back at `profiles/example/taxonomy/v1.yaml` and run `docker compose up -d worker`, or the worker keeps labelling into `v2`.
**That promotion-level flip is the whole of what "rollback" means here.**
It does not rewrite anything already stamped `v2`: an item classified, cached, reviewed, or exported while `v2` was current keeps `taxonomy_version = 'v2'` on its own row regardless of which version is current now.
Rolling back changes which version *new* lookups resolve against, nothing that already happened under the old current version.

### What the manual procedure leaves to the operator

Migrating a taxonomy version in the full sense the design describes needs more than the load/promote steps above, and none of the following is automated:

- **Corpus relabelling.**
  The labelled invoice corpus every trained tier learns from is labelled into the current category set, so a changed category set means relabelling it - at least the categories the change touches - and re-scoring the gold set's affected rows before any model is rebuilt on it.
- **Tier-1 retrain and registration.** An adapter now wraps a trained tier-1 model into a tier - see [tier1-model-bundle.md](tier1-model-bundle.md) - but retraining for a new taxonomy version is manual: `taxonomy migrate`, which would have rebuilt a bundle, is descoped by decision. A rebuilt bundle is selected by path, since the design has no model registry.
- **Tier-2 index rebuild** - `einvoice tier2 build` produces a new index against the new label set (see [tier2-semantic-index.md](tier2-semantic-index.md)), but nothing runs it automatically on a promotion.
- **Tier-3 retrain** - a fine-tuned classifier labels into a fixed set of logit columns decided at training time, unlike the LLM tier 3, which reads the taxonomy at run time and needs no retrain, though its pack's excerpts must describe the new categories and its operating points are read again (see [tier3-model.md](tier3-model.md#an-llm-as-tier-3)).
  It is a manual step like the other two, since `taxonomy migrate` is descoped.

A taxonomy migration performed today changes the label space the cascade validates categories against, and nothing rebuilds a model to match it automatically.
Whichever of tiers 1, 2 and 3 is configured with a trained artifact is pinned to the taxonomy version it was built against: `load_tier1`, a tier-2 index load, and `load_tier3` each refuse once the run's taxonomy version no longer matches the artifact's own (see [tier1-model-bundle.md](tier1-model-bundle.md) and [tier3-model.md](tier3-model.md)), so a promotion that outpaces a retrain surfaces as a refusal at the next run rather than as a model silently answering into the wrong label space.
A stub classifier at any tier has no such pin and answers regardless, exactly as before.

**The order that avoids a wasted rebuild:** retrain tier 1, rebuild the tier-2 index and retrain tier 3 against the new taxonomy version first, promote the taxonomy second, then invalidate the cache for every tier a new artifact replaced (`einvoice cache invalidate --source-tier tier1 --reason "..."`, again for `tier2`, again for `tier3`) - `taxonomy promote`'s own full-cache invalidation already covers the taxonomy-version half of this, but a swapped model or index is a separate mandatory invalidation each, and the cache does not know an artifact changed just because the taxonomy did.

---

## Retuning the Threshold Bands

Retuning is choosing one operating point per band: the confidence threshold that clears a required precision.
That single table therefore encodes two decisions at once, not one - the accuracy bar for each band, and, through coverage, how much of that band's traffic clears the bar automatically versus escalating.
Precision and coverage at every band's current threshold come from `einvoice tier2 evaluate --policy`, `einvoice tier3 evaluate --policy`, and for tier 1 `python -m training.tier1.evaluate_gold --policy`, which scores a bundle on the hand-labelled gold set.

### Two facts that decide how this feels day to day

- **A loaded policy version is immutable, exactly like the taxonomy.**
  `load_threshold_policy` raises `VersionExists` on a second `load` of the same version, so editing a loaded file in place and reloading is refused, and every retune - even one band, even one tau - needs a new version name.
  The example pack ships `v1`, so the examples below write `v2`.
- **Promotion never invalidates the cache, under any flag** - `threshold-policy promote` does not even have a `--no-cache-invalidation` flag to pass, because there is nothing for it to skip.
  A new policy changes only which entries are strong enough for which item's band; that is recomputed by the admission check on every lookup, so no cached answer becomes wrong the way a taxonomy change makes one wrong.
  Discarding a valid cache on every retune would make an operator reluctant to tune the bands at all, which is the property this design protects.

### Writing the new policy

**Tier 1's and tier 3's taus are chosen by `training.operating_points`, not by hand.**
[tier1-model-bundle.md](tier1-model-bundle.md) ("Per-band operating points") holds its rule.
`score` runs every gold line through the cascade's own normalization, numeric short-circuit and intake rules and then through tier 1 and tier 3; `select` chooses, on the gold set's tune half, the lowest tau at which the 95% Wilson lower bound on precision meets each band's target, and reports the test half at the chosen points:

```bash
python -m training.operating_points score \
  --gold <data-dir>/gold.jsonl \
  --split <data-dir>/gold-split.json \
  --tier1-model <tier-1 bundle> --tier3-model <tier-3 model> \
  --intake-rules profiles/example/intake_rules/v1.yaml \
  --out <data-dir>/operating-points/scored.jsonl
python -m training.operating_points select \
  --scored <data-dir>/operating-points/scored.jsonl \
  --base-policy profiles/example/thresholds/v1.yaml --version v2 \
  --provenance "Scored: tier-1 bundle <version>, tier-3 model <version>, intake rules v1." \
  --out profiles/example/thresholds/v2.yaml --report <data-dir>/operating-points/report.json
```

**For the LLM tier, `score` reads tier 3's answers from labelling runs instead of a model, so no model is called.**
`--tier3-answers` takes one or more run directories whose `answers.jsonl` answer gold by key, one run for the tune half and one for the test half, and scores each answer by agreement with tier 1's top answer, as the runtime tier does:

```bash
python -m training.operating_points score \
  --gold <data-dir>/gold.jsonl \
  --split <data-dir>/gold-split.json \
  --tier1-model <tier-1 bundle> \
  --tier3-answers <runs-dir>/<tune run> <runs-dir>/<test run> \
  --intake-rules profiles/example/intake_rules/v1.yaml \
  --out <data-dir>/operating-points/scored-llm.jsonl
```

`--tier3-answers-condition` picks which condition of the runs to read, `excerpts@50` by default, and a key answered two ways across the runs, or a gold line reaching the tiers with no answer, refuses.
The runs must have asked the model, effort, lines per request, excerpts and rule the deployment will run, since the points hold for that configuration alone; `select` then runs as above.

**A policy read this way holds for the tier-1 bundle it was read against, under the normalization and intake rules it was scored with, in a cascade without tier 2**, and carries its base policy's tau2 unused.
A pack that ships several such versions records in its own guide which artifacts each was read for, so an operator can tell which one a deployment's pair calls for.

`score` normalizes with `canonical-v1` unless `--normalization` names another, and refuses a bundle or model built under a different one.
Pass the bundle and model the deployment will actually run: the points are read off that pair and say nothing about another, so a tier-1 or tier-3 swap is followed by both commands and a new policy version.
`select` copies every band's tau2 and value range from `--base-policy` unchanged, and reads each tau3 on what that band's tau1 leaves, so the tau3 it writes describes a cascade run without tier 2.
`--tau3-target BAND=PRECISION`, repeatable, reads that band's tau3 against its own target while tau1 keeps the band's: where tier 3 cannot reach the band's target at any confidence, the policy holds every line tier 1 leaves for review, and a lower tier-3 target trades review work for accepted error.
The policy's description and the report record each such target; [reapply-threshold-policy.md](reapply-threshold-policy.md) applies the result to the lines the old policy already held.
A tau2 change is the one edit still made by hand in the written file, read off `einvoice tier2 evaluate --policy`; give the edited file its own version name too.
Read `report.json`'s `test` block before going further: it is the held-out figure for the points just chosen, and the only preview of a retune this repository has.

### Deploying it

Get `profiles/example/thresholds/v2.yaml` into the deployed stack the same way as the taxonomy case above - rebuild, set `EINVOICE_IMAGE_TAG`, `docker compose up -d`.

```bash
docker compose run --rm einvoice threshold-policy load --file profiles/example/thresholds/v2.yaml
docker compose run --rm einvoice threshold-policy promote --version v2
```

`threshold-policy promote` prints only `promoted threshold policy v2` - no cache count, because none was removed.
It takes its own advisory lock, named `threshold-policy` rather than `taxonomy`.
That is a deliberate difference, not an oversight: what must not overlap is two policy promotions racing over which version is current, and a `classify` batch already resolved its policy at job start, so a threshold retune neither waits on a running batch nor blocks one from starting.

Then set `EINVOICE_POLICY=profiles/example/thresholds/v2.yaml` in `.env` and recreate the worker, since the promotion alone changes nothing the worker holds:

```bash
docker compose up -d worker
```

### Observing the effect

```bash
docker compose run --rm einvoice report --since-hours 24
```

Read the `by threshold band` section - one row per `(band, state)` pair - to see how outcomes shifted since the retune.
The dashboard's "Outcomes by threshold band" panel renders the same `MetricsStore.band_outcomes` data as a pivoted table, band against state, so either surface answers the same question; there is no separate SQL path that could disagree with `report`.

### Rollback

```bash
docker compose run --rm einvoice threshold-policy promote --version v1
```

Promote whichever version was current before, `v1` here, then point `EINVOICE_POLICY` back at its file and run `docker compose up -d worker`.
Simpler than the taxonomy case, since there is no cache to reconsider either way: the old version's rows are still present, the promotion just flips `is_current` back.

### Not built

**`threshold-policy simulate` is not built**, and is descoped by decision; it is the command a reader will most expect here - something that previews a candidate policy's effect on coverage and precision against live traffic before promoting it.
The preview that exists is offline: `select`'s test-half report on gold, and the evaluate commands above at each band's tau.
What a promoted policy does to live traffic is observed afterwards, through `report` or the dashboard.

---

## Retraining a Model

Tier 1 is trained with `training/tier1/train.py` and packaged with `training/tier1/bundle.py`, covered in [tier1-model-bundle.md](tier1-model-bundle.md).
A tier-2 index is rebuilt with `einvoice tier2 build` ([tier2-semantic-index.md](tier2-semantic-index.md)) and a tier-3 model with `einvoice tier3 build` ([tier3-model.md](tier3-model.md)).

**Retraining and rebuilding a bundle does not, by itself, change what the pipeline serves.**
The cache is keyed by normalization and normalized description, with no record of which classifier version answered, so an item already cached under the old bundle keeps being served the old bundle's answer even after `--tier1-model`/`EINVOICE_TIER1_MODEL` points at the new one.
Run `einvoice cache invalidate --source-tier tier1 --reason "retrained tier-1 model"` as part of the swap, the same way a taxonomy promotion invalidates the cache.
Skipped, the retrained model's answers lose to the old model's cached ones across the 85-90% of traffic the cache carries, and the run reports those as ordinary cache hits - see [tier1-model-bundle.md](tier1-model-bundle.md) for the full command and what it looks like when this is skipped.
For the swap itself - where the artifact goes, the `.env` line, the invalidation and the recreate - follow [container-deployment.md](container-deployment.md#swapping-a-model).

---

## Switching to the canonical normalization

`canonical-v1` is registered in `einvoice/normalize.py` but is not the runtime default: `conservative` still is.
It is the canonical form `preprocessor/canonical.py` computes, and the same string is the labelling key, the input every tier trained on labelled invoice lines learned from, and the cache key.
Switching changes what every tier is allowed to load, since each artifact records the normalization it was built under and refuses to load under another, and it starts the cache cold for the new normalization.
Do the steps in this order.
The placeholders below, `<tier-1 version>`, `<tier-3 version>`, `<rules>` and `<policy>`, are the deployment's own; a pack that has made this switch records its values in its own guide.

### Preconditions

- **A tier-1 bundle built under `canonical-v1`.**
  `python -m training.tier1.train` defaults to that normalization and records it as the bundle's `input_normalization`.
  The bundle this repository commits a manifest for, `svc-cal-80000-20260928-2bf0ee33`, is `conservative` and is refused under the canonical form.
- **A tier-3 model built under `canonical-v1`**, trained as [tier3-model.md](tier3-model.md) ("Training on the labelled invoice corpus") describes and built with `einvoice tier3 build --normalization canonical-v1`.
  The committed `distilbert-5000` is `conservative` and is refused.
- **Both of those artifacts, delivered whole.**
  Neither is committed, not even as a manifest: each one's parity fixture, and the tier-3 model's `holdout.jsonl`, are invoice lines, which are never committed.
  They are handed over separately, as one directory each, and step 2 below says where each goes.
- **No tier 2.**
  An index of invoice lines under the canonical form was measured end to end on gold and lowered accuracy, so none is shipped and a canonical deployment runs `--no-tier2`; [tier2-semantic-index.md](tier2-semantic-index.md) says so.
  Every committed index is `conservative`, and an unset index does not mean no tier 2: it runs the placeholder classifier.
- **The pack's intake rules, `<pack>/intake_rules/<rules>.yaml`.**
  Enable them together with the canonical normalization: the template families are filtered out of tier-1 training under canonical, so a deployment that normalizes canonically without the rules sends those rows to a model that never saw them.
- **A threshold policy `<pack>/thresholds/<policy>.yaml` read for that pair.**
  Its tau1 and tau3 are read off gold's tune half under `canonical-v1`, with those intake rules, for that tier-1 bundle and tier-3 model, in a cascade without tier 2, as "Retuning the Threshold Bands" above describes; its tau2 is carried unchanged, and unused here.
  **It holds only for that pair**: a deployment running a different tier-1 bundle or tier-3 model writes its own version and uses that instead.
  In a band where tier 3 reaches no target its tau3 is 1.0, so every line tier 1 does not admit there goes to review.
- **Or, for the LLM tier, a policy read for the same tier-1 bundle with the LLM as tier 3, and no tier-3 model.**
  [tier3-model.md](tier3-model.md#an-llm-as-tier-3) sets the tier up and says how its policy is read.
  Use that policy in steps 3 and 4, set the `EINVOICE_TIER3_LLM_*` lines instead of `EINVOICE_TIER3_MODEL`, and skip the tier-3 row of step 2.

### Procedure

1. **Drain, then stop the worker**, so nothing is classifying or ingesting.
   Ingest stores `normalized_description` on the row at ingest time, so a row ingested under `conservative` and classified under the canonical form would carry text the new normalization never produces.
   The worker does not stop by itself, so check that nothing is pending before stopping it.
   The drain is done when the report's `by state` section lists no `PENDING` row (ingested, waiting for tiers 1 and 2), no `PROCESSING` row (claimed by a tier-1/2 chunk in flight) and no `TIER3_PROCESSING` row (claimed by a tier-3 chunk in flight).
   `AWAITING_TIER3` rows may stay: recording a tier-3 result rewrites their `normalized_description` under the normalization then configured, so the canonical tier 3 drains them after the switch.
   Run the report with no `--since-hours`: that section counts items by when they arrived, so any window leaves out a backlog older than it, and only the whole history is sure to reach the oldest row still pending.

   ```bash
   docker compose run --rm einvoice report
   docker compose stop worker
   ```

2. **Put the artifacts in place** under `./models` on the host, which every container sees read-only at `/models`.
   Copy each delivered directory whole, with every file in it, and name the directory after the artifact's version:

   | Artifact | Files | Goes to |
   |---|---|---|
   | Tier-1 bundle | `manifest.json`, `parity.jsonl`, `pipeline.joblib` | `models/tier1/<tier-1 version>/` |
   | Tier-3 model | `manifest.json`, `parity.jsonl`, `model.onnx`, `tokenizer.json`, `holdout.jsonl` | `models/tier3/<tier-3 version>/` |

   The loaders do not read the directory name, but the version is what `.env`, the audit rows and this page call each artifact, so a directory named otherwise is one an operator cannot match to anything.
   Leave the committed `conservative` directories beside them; they are what switching back runs.
   Each load checks every file against the hash its manifest records and replays the parity fixture, so a truncated or partial copy refuses the worker's start, naming the file, rather than classifying with it.
   The files must be readable by the container's uid, 10001; the rest of each one's checks are its run-book's: [tier1-model-bundle.md](tier1-model-bundle.md) and [tier3-model.md](tier3-model.md).

3. **Edit the configuration.**
   `.env` and compose edits are safe while the worker is stopped, and nothing starts it here.
   In `.env`:

   ```
   EINVOICE_NORMALIZATION=canonical-v1
   EINVOICE_INTAKE_RULES=<pack>/intake_rules/<rules>.yaml
   EINVOICE_POLICY=<pack>/thresholds/<policy>.yaml
   EINVOICE_TIER1_MODEL=/models/tier1/<tier-1 version>
   EINVOICE_TIER3_MODEL=/models/tier3/<tier-3 version>
   ```

   The model paths are container paths.
   `compose.yaml` fixes the worker's `command: ["worker"]`, so `.env` cannot carry the `--no-tier2` flag; add it in a `compose.override.yaml` beside `compose.yaml`, which compose merges in by itself:

   ```yaml
   services:
     worker:
       command: ["worker", "--no-tier2"]
   ```

   With the flag the worker never reads `EINVOICE_TIER2_INDEX`, so a `conservative` index left set there is harmless, and it is a backstop: a worker started without the override then refuses at load, where an unset index would let it start and run the placeholder tier 2 on live items.

4. **Load and promote the policy** in the reference store, so what it reports as current matches what the worker will run:

   ```bash
   docker compose run --rm einvoice threshold-policy load --file <pack>/thresholds/<policy>.yaml
   docker compose run --rm einvoice threshold-policy promote --version <policy>
   ```

   `load` refuses a version already loaded; if it is, only the promotion is needed.

5. **Optionally reclaim the old entries.**
   Each entry is keyed by the normalization that wrote it, so none written under `conservative` is ever read under the new normalization; they are dead rows, and this removes them.
   Run it only here, with the worker stopped: later, `--all` also removes the entries the new normalization has written.

   ```bash
   docker compose run --rm einvoice cache invalidate --all --reason "switched normalization to canonical-v1"
   ```

   This step also stands in for the tier-1 and tier-3 swap invalidations, since a deployment that has never run canonically holds no entry under the new fingerprint for an old model to have written.
   One that has run canonically before must run this step, or `cache invalidate --source-tier tier1` and `--source-tier tier3`, whichever it prefers.

6. **Start the worker** on the new configuration.
   This is the only step that starts it, and `docker compose up -d` is what reads the edited `.env`; `docker compose restart` does not.

   ```bash
   docker compose up -d worker
   ```

7. **Check** with `einvoice report` that template rows now resolve with source `intake_rule`, that numeric-only rows are `UNCLASSIFIABLE_NUMERIC`, and that lines an intake pattern calls out of scope are `OUT_OF_SCOPE`.

Rows classified before the switch keep the result they were given; only the cache is reset.

**Which rules produced a result is recorded.**
Migration `007_out_of_scope_and_intake_lineage.sql` added `intake_rules_version` and `intake_rule` to `invoice_items` and `classified_items_output`, and the cascade writes both on every row an intake rule ends, so an audit can tell a result from rules `v1` from one from `v2`, and name the family or pattern that fired.

**Switching back** is the same procedure in reverse: drain and stop, restore `conservative`, the `conservative` artifacts and policy, remove the override, promote the old policy, and `docker compose up -d worker`.
The canonical entries become dead rows the same way.
