# Tier-1 Model Bundle

Covers the trained tier-1 model as an artifact: what a bundle is, how to train and package one, how a load refuses one that cannot be trusted, how to run, evaluate and install it, and how its per-band operating points are read off gold.

## The bundle in service

`models/tier1/` holds one bundle: `svc-cal-80000-20260928-2bf0ee33`, named `tier1.svc-cal`, a word+char TF-IDF into a calibrated one-vs-rest `LinearSVC`, trained on the procurement corpus under `conservative` normalization in the taxonomy's own label space.
Only its manifest and parity fixture are in git; `pipeline.joblib` is supplied by whoever builds or holds the bundle.

How good it is, in brief:

- **Held out on the procurement corpus**, over 360,431 test rows of any length, 70.12% accuracy and 51.72% macro F1; at a tier-1 threshold of 0.70 it admits 38.4% of rows at 90.5% accuracy (the manifest's `metrics`).
- **On real invoice text** it is much weaker: on a provisional consensus gold set it scored 0.575 accuracy, which is why operating points are read off a bundle trained on labelled invoice text instead.
- **On a 15,279,869-row unlabelled consumption corpus** it admits 5.57% at 0.70. That is coverage, not accuracy, since that corpus carries no labels.

**Which threshold policy pairs with it.**
This bundle runs under the country pack's starting policy, `thresholds/v1.yaml`, which is not calibrated to it.
A policy read off another bundle, as "Per-band operating points" below describes, applies thresholds never measured on this one.
A pack that carries such versions records in its own guide which bundle each was read for.

Deploying any bundle is a tier-1 model swap, and a swap requires `einvoice cache invalidate --source-tier tier1` with the worker stopped; nothing runs it for you.

## What a bundle is

A bundle is a directory holding three files: the fitted model, a manifest that pins its identity, and a fixture proving it still answers the way it did when it was built.
The weights are a pickle, so the manifest's job is to make everything the pickle cannot say checkable: which text cleaning and normalization the weights were fitted to, which taxonomy the class indices point into, which library versions produced it, and whether the loaded model still behaves as it did at build time.

| File | Format | What it is for |
|---|---|---|
| `pipeline.joblib` | joblib pickle | The fitted pipeline. Untracked, matched by the repository's `*.joblib` gitignore rule. |
| `manifest.json` | JSON | Schema, name, version, taxonomy version, cleaning and normalization fingerprints, the class list and its unreachable categories, library versions, hyperparameters, training provenance, metrics, and the raw-versus-normalized divergence. Tracked. |
| `parity.jsonl` | JSON Lines | Raw descriptions (200 by default), each with its normalized form and the category and confidence the model answered at build time. Tracked. |

`einvoice/bundles.py` defines the format (`BundleManifest`, `Bundle`, `read_bundle`) and is stdlib-only, since the runtime reads it and must not need scikit-learn to say what a bundle is.
`training/tier1/bundle.py` is the only writer, and it imports the runtime module; the reverse import never happens.

## Building one

### Step 1: train

`training/tier1/train.py` is the training path.
It defaults to the logistic-regression recipe (`--model lr-ovr`) and `--min-tokens 3`, so reproducing the bundle in service takes the flags below explicitly:

```bash
python -m training.tier1.train --variant procurement-only --normalization conservative \
    --model svc-calibrated --vectorizer word-char --min-tokens 1 --n-jobs 8 \
    --procurement <data-dir>/procurement.csv --lookup <data-dir>/procurement-categories.xlsx \
    --out <data-dir>/tier1-train
```

`--variant` chooses the corpus: `procurement-only`, `invoice-only` (rows from `--invoice-corpus`, a labelled `corpus.jsonl`), or `mixed` (both).
For any variant using invoice rows pass `--withhold <gold keys> --groups <groups>`, which refuses before fitting to train on a row sharing a key or near-duplicate group with the gold set.
`--n-jobs` bounds memory as well as time: liblinear copies its training matrix per fit, about 1.5 GB per fold at this corpus's density, so 8 is the ceiling on a 30 GB machine.

The output directory holds the fitted pipeline, the label encoder, the train and test splits, `split.jsonl` (every row's split, origin and key), `cleaning_fingerprint.txt` and `training_extra.json`.
The legacy notebook behind the retired logistic-regression bundle, `training/tier1/improved_pipeline.ipynb`, was deleted on 2026-11-17 and is in git history.

### Normalization

`--normalization` names the cascade normalization the bundle will be served under: `canonical-v1` (the default) or `conservative`.
`train.py` normalizes each description and then applies `clean_text`, which is exactly the text the cascade hands the model, so a `train.py` bundle records zero divergence in its manifest.
`bundle.py` carries `training_extra.json`'s `input_normalization` into the manifest, the fingerprint, the version and the parity fixture.

Under `canonical-v1`, `prepare` drops two kinds of row before cleaning, because the cascade answers them before tier 1: a row whose canonical text has no letter (the numeric short-circuit), and a row matching a template family or intake pattern the shipped intake rules map to a category (`training.tier1.train.gated_rules`).
`training_extra.json` records the counts in `intake_gate` and the rules version in `intake_gate_rules`; under `conservative` the gate is off.

A canonical-form bundle's `parity.jsonl` carries four probe rows after its sampled ones (`CANONICAL_PARITY_PROBES`): a template, a vehicle named by its plate, a mojibake word and a unit fused to its quantity.
It loads only under `--normalization canonical-v1`, and is meant to run with the pack's intake rules (`--intake-rules <pack>/intake_rules/<version>.yaml`), since it was never fitted to template text.
Switching the runtime to the canonical form is a procedure, not a flag: [`reference-data-changes.md`](reference-data-changes.md#switching-to-the-canonical-normalization).

### Step 2: package the bundle

```bash
python -m training.tier1.bundle --from <data-dir>/tier1-train --out <data-dir>/bundles --parity-samples 200 \
    --samples-from <data-dir>/procurement.csv
```

This recomputes accuracy, weighted and macro F1 and an eight-point coverage curve from the test split rather than trusting the training run's printed numbers, draws `--parity-samples` raw descriptions deterministically from `--samples-from`, and writes the bundle to `<out>/<version>/`.
The name comes from `training_extra.json` (`tier1.svc-cal` or `tier1.lr-ovr`), so `--name` is rarely needed.

First it compares the training run's `cleaning_fingerprint.txt` against `preprocessor.tier1_cleaning.behaviour_fingerprint()` as computed now; a missing or disagreeing file refuses the build, since the weights were fitted to a cleaning that no longer exists.

**The recorded metrics describe a filtered population, not the traffic the classifier sees.**
They are computed over rows that survived `--min-tokens` and the removal of texts mapping to more than one category; the manifest's `training` block records both filters (`min_tokens_filter`, `excludes_conflicting_labels`).
`Tier1BundleClassifier` applies neither at prediction time.

### The version is derived, not assigned

`training/tier1/bundle.py::_version` hashes the model's name, the hyperparameters read off the fitted objects, `_model_digest(pipeline)`, the cleaning fingerprint and the normalization fingerprint, and folds an eight-character digest into a name shaped like `svc-cal-80000-<date>-<digest>`.
`_model_digest` hashes what the model would answer - each vectorizer's vocabulary and idf, and each one-vs-rest estimator's coefficients, intercept and classes, per calibration fold with its sigmoid parameters for a calibrated bundle - not the pickled bytes.
Hashing the pickle would embed `TfidfVectorizer._stop_words_id`, a process-local memory address, and move the version on every rebuild.
Two bundles built on the same day from the same weights, hyperparameters, cleaning and normalization carry the same version, and two differing in any one never do; the build date is folded in, so an identical rebuild on a later day gets a new version.

### Committing it

Only `manifest.json` and `parity.jsonl` are committed, and `models/tier1/` holds exactly the bundle in service (`einvoice/tests/test_documentation.py` checks for one), so move the new directory in, remove the one it replaces, and stage the two files:

```bash
git add models/tier1/<version>/manifest.json models/tier1/<version>/parity.jsonl
```

## Verifying one

`einvoice.tier1.load_tier1(path, *, taxonomy_version=None, normalization=None, top_k=5, verify_parity=True)` is the only way the cascade loads a bundle, and it refuses anything it cannot show to be intact.
`classify-batch`, `classify`, the worker, `evaluate_gold` and `operating_points` all call it with the run's own taxonomy and normalization, so every check is live on every run.
Each failure raises `BundleError`:

1. **`verify_artifacts`** - every file the manifest declares is present and matches its recorded sha256.
2. **`verify_cleaning`** - the cleaning fingerprint this process computes matches the manifest's. Fires when `preprocessor/tier1_cleaning.py` changed behaviour after the build.
3. **`verify_taxonomy`** - the bundle's `taxonomy_version` matches the run's, since its class indices mean nothing against another taxonomy.
4. **`verify_normalization`** - the run's normalization has the name the bundle was built under, and the same fingerprint. A different name refuses with a message naming both; the same name with a different fingerprint means the normalization changed after the build.
5. **`verify_parity`** - every row of `parity.jsonl` is replayed through the loaded classifier and must return the recorded category, and a confidence within `confidence_tolerance`.

The first four pin identity; parity catches a library change that still imports cleanly and answers differently, and `verify_parity=False` exists only for diagnosing a parity failure from Python.

## Running a batch with one

```bash
python -m einvoice classify-batch \
  --input profiles/example/fixtures/smoke-items.jsonl \
  --output /tmp/smoke-tier1.csv \
  --tier1-model models/tier1/svc-cal-80000-20260928-2bf0ee33 --no-tier2 --no-tier3
```

`--tier1-model` (or `EINVOICE_TIER1_MODEL`) points at a bundle directory; omitted, the run falls back to the placeholder `StubClassifier`.
`--no-tier2` and `--no-tier3` isolate tier 1, leaving escalating items in `AWAITING_TIER3`.

The summary reads like this:

```
tier 1: tier1.svc-cal svc-cal-80000-20260928-2bf0ee33
tier 2: off
tier 3: off
6 rows written to /tmp/smoke-tier1.csv
normalization: conservative   cache: read_write   entries: 4

by final_source
  tier1                           4   66.7%
  none                            1   16.7%
  numeric_fallback                1   16.7%

by state
  DONE                            4   66.7%
  AWAITING_TIER3                  1   16.7%
  UNCLASSIFIABLE_NUMERIC          1   16.7%

by threshold band
  low                             4   66.7%
  standard                        1   16.7%
  high                            1   16.7%
```

`by final_source` is the routing outcome: `tier1` answered above its band, `cache` an earlier entry answered, `numeric_fallback` the numeric short-circuit fired, `intake_rule` (with `--intake-rules`) a rule labelled the line, and `none` every configured tier declined.
The cache admission breakdown is printed only by the Postgres-backed `einvoice report`.

**An input file with no value column** resolves every row to the policy's `unknown_value_band`, `standard` (tau1 0.70 in v1).
`--strict-unknown-value` uses the policy's highest-value band instead, `critical`, for a run that would rather a missing value cost escalation than acceptance.
On a retail file with no values, measured with the retired logistic-regression bundle, the share reaching tau1 differed by more than an order of magnitude between the two, so map `--value-column` whenever the source has one.

## Evaluating on gold

`training/tier1/evaluate_gold.py` scores a bundle on the hand-adjudicated gold set, under the normalization its manifest names, after dropping the rows the cascade answers before tier 1:

```bash
python -m training.tier1.evaluate_gold --bundle models/tier1/<version> \
  --gold <data-dir>/gold.jsonl --policy profiles/example/thresholds/v1.yaml \
  --reference-bundle <reference bundle> --point <label> --json report.json
```

The headline is coverage at equal precision: the widest coverage the bundle reaches without its precision falling below what `--reference-bundle` reaches at the policy's standard-band tau1, beside coverage at 0.85 and 0.90 precision, per-category precision and recall, Brier score and expected calibration error.
It also counts out-of-scope gold lines the bundle answers at the standard band, since each is a wrong answer that gets cached.
`--provisional` scores an LLM-consensus set instead of human gold, and the report says so.

## Per-band operating points

A band's tau is the lowest threshold, on a grid of 0.00 to 1.00 in steps of 0.01, at which the lower bound of a 95% Wilson interval on precision meets the band's target (0.85 `low`, 0.90 `standard`, 0.95 `high`, 0.97 `critical`).
Two commands produce a policy: the first scores every gold line through the cascade's own normalization, numeric short-circuit and intake rules and then through each tier; the second chooses on the gold tune half and reports the test half at the chosen points.

```bash
python -m training.operating_points score \
  --gold <data-dir>/gold.jsonl \
  --split <data-dir>/gold-split.json \
  --tier1-model <bundle> --tier3-model <tier-3 model> \
  --intake-rules profiles/example/intake_rules/v1.yaml --out scored.jsonl
python -m training.operating_points select --scored scored.jsonl \
  --base-policy profiles/example/thresholds/v1.yaml --version v2 \
  --provenance "Scored: tier-1 bundle <version>, tier-3 model <version>, intake rules v1." \
  --out profiles/example/thresholds/v2.yaml --report report.json
```

`score` normalizes with `canonical-v1` unless given `--normalization`, so scoring a `conservative` bundle such as the one in service takes `--normalization conservative`, or the load refuses it.
A gold line an intake rule or the numeric short-circuit ends never counts, and a gold out-of-scope line a tier answers counts as wrong.
Tier 3's point in a band is read on what that band's tau1 leaves, so it differs per band and describes a run without tier 2.
A band whose target no threshold meets gets 1.0, the highest a policy may hold; that still admits an answer calibrated to exactly 1.0, so the band's note says how many tune answers reach 1.0 and at what lower bound.

These points belong to the bundle pair they were scored with and say nothing about another: a different tier-1 bundle or tier-3 model needs both commands run again and a new policy version.
A pack that ships policies read this way records each one's figures, and the bundle pair it holds for, beside its own data.

## Installing it

`compose.yaml`'s `worker` and `einvoice` services bind-mount the repository's `./models` read-only at `/models`.
No bundle is baked into the image (`.dockerignore` excludes `models`), so installing one means placing its directory, `pipeline.joblib` included, under `./models/tier1/` on the host that runs `docker compose`, by an ordinary file copy.
It must be readable by uid 10001; a checkout restricted to its owner gives the container a `PermissionError`, fixed by `chmod -R go+rX models` on the host.

Then set, in `.env`, the path as the container sees it:

```
EINVOICE_TIER1_MODEL=/models/tier1/<version>
```

Bringing the worker onto the new bundle is a model swap, whose order of stopping, invalidating and restarting is in [container-deployment.md](container-deployment.md#swapping-a-model).
The swap requires `einvoice cache invalidate --source-tier tier1`: the cache is keyed by normalization and normalized description with no record of which model answered, so skipped, the cache keeps serving the previous model's answers as ordinary hits.
With the LLM tier 3 configured, it also requires `einvoice cache invalidate --source-tier tier3`: every cached LLM answer carries the old tier 1's confidence, and its tau3 was read for that bundle alone ([tier3-model.md](tier3-model.md#an-llm-as-tier-3)).

## Upgrading scikit-learn

`uv.lock` holds scikit-learn at the release the committed bundle's manifest records under `libraries`, and `test_the_lock_holds_the_scikit_learn_every_committed_bundle_was_trained_under` fails any change that moves one without the other.
A pickle is only guaranteed to load under the release that wrote it, so the upgrade is a retrain: move the lock with `uv lock --upgrade-package scikit-learn`, retrain and rebuild the bundle under it as above, commit the lock and the new bundle together, and run the tier-1 cache invalidation the swap requires.
Dependabot proposes each release as its own pull request, which stays red until that is done.

What 1.10 changes, measured on 14 December 2026 against 1.9.1:

- `LogisticRegression` deprecates `C` in favour of `alpha` (`alpha = 1/C`), with `C` removed in 1.14, and renders an explicit `C=1.0` in its repr.
  `build_classifier("lr-ovr")` passes `C=1.0`, so under 1.10 it raises a `FutureWarning`, its manifest's `classifier` string gains `C=1.0`, and `test_the_lr_classifier_renders_as_the_committed_manifest_records_it` fails until the constant and the call move to `alpha`.
- `LinearSVC` and `CalibratedClassifierCV`, the default bundle's classifier, render as before.
- The committed `svc-cal` bundle loads under 1.10 with an `InconsistentVersionWarning` per estimator, passes parity, and answers the 2,996 gold rows and 100,000 corpus rows with the same top category and the same confidence, bit for bit.

## What a future editor would otherwise undo

- **The adapter cleans `ctx.normalized`, never the raw text.** The cache is keyed by the normalized description, so a tier input that is not a function of that key lets two items sharing a cache key receive each other's answers.
- **A bundle's version is derived from what the model answers**, and **`verify_parity` is the load-time gate**, both as set out above.
- **No model registry, by decision.** A bundle is selected by path, and its manifest's digests and replayed fixture are what the load trusts; there is no promotion step for a tier-1 bundle, and a swap is an operator editing a path.
