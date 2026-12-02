# Tier-3 Model

Covers the trained tier-3 classifier as an artifact: preparing its corpus, fine-tuning and exporting it, building a servable model, verifying and evaluating one, running it over `AWAITING_TIER3`, and what a swap owes the cache.
It also covers the alternative, an LLM as tier 3, in [its own section](#an-llm-as-tier-3).

Tier 3 is either a fine-tuned transformer served as ONNX or an LLM on Microsoft Foundry, selected by configuration; a deployment runs one or the other.
The format rhymes with the tier-1 bundle's ([tier1-model-bundle.md](tier1-model-bundle.md)) and the tier-2 index's ([tier2-semantic-index.md](tier2-semantic-index.md)): a manifest that pins identity, a fixture replayed at load, a version derived rather than assigned, and a cache invalidation the operator owes on a swap.

---

## The model in service

`models/tier3/distilbert-5000` holds `tier3-model-79-20260915-273300e0`: `distilbert-base-multilingual-cased` fine-tuned on procurement-corpus text, under `conservative`, against taxonomy v1, with 79 labels.
It is the model the default configuration (`conservative`, threshold policy v1) names in `.env.example`.
On its own 29,057-row holdout it scores accuracy 0.6125 and macro F1 0.5523 with an expected calibration error of 0.0085; that is procurement text, and says nothing about invoice lines.

A canonical deployment (`canonical-v1`) needs a model trained on the labelled invoice corpus instead, built as "Training on the labelled invoice corpus" below describes, with its operating points read beside the tier-1 bundle it will run with.
A pack whose policies were read for such a model records which model each holds for.

---

## What a tier-3 model is

A model is a directory holding five files.

| File | Format | What it is for |
|---|---|---|
| `model.onnx` | ONNX graph | The fine-tuned sequence-classification head. Untracked. |
| `tokenizer.json` | tokenizers format | The base model's tokenizer, saved with the graph. Untracked. |
| `holdout.jsonl` | JSON Lines | The slice held back from training, which `einvoice tier3 evaluate` reads when no `--corpus` is given. Untracked. |
| `manifest.json` | JSON | Schema, name, version, taxonomy version, the base model id, the label list and its unreachable ids, max sequence length, padding, the score rule, the calibrator's knots, library versions, training provenance, and a sha256 per artifact. Tracked. |
| `parity.jsonl` | JSON Lines | Recorded answers (200 by default), each a normalized description with the category and confidence the model answered at build time. Tracked. |

`einvoice/tier3_models.py` defines the format and every refusal a load makes, stdlib and numpy only; `einvoice/tier3_build.py` is its only writer; `einvoice/tier3.py` holds `Tier3Classifier` and `load_tier3`, which the cascade calls.
`.gitignore`'s `models/tier3/*/*` rule keeps the three untracked files out of git, so a clone carries only the manifest and the fixture.

---

## Building one

### Step 1: prepare the corpus

For the procurement model, `training.procurement_corpus` extracts, prepares and caps `data/procurement.csv` the same way for tiers 1, 2 and 3; `training/AGENTS.md` describes the file and its crosswalk join.

```bash
python -m training.procurement_corpus --out /tmp/tier3-corpus.jsonl --max-per-category 5000
```

The cap is higher than tier 2's 500, since more examples per category buy the fine-tune more without changing what an epoch costs per row.
The label is the taxonomy's id, and `terrenos_edificios_estructuras_y_vias` is unreachable from this corpus: no UNSPSC class maps to it, so every manifest built from it records it under `unreachable_category_ids`.

### Step 2: fine-tune and export

`training/tier3/train.py` runs on a machine with torch and preferably a GPU (`--device cuda`, `mps` or `cpu`, detected when omitted); the runtime and the image never import it.

```bash
python -m training.tier3.train \
  --corpus /tmp/tier3-corpus.jsonl \
  --out /tmp/tier3-export \
  --calibration-fraction 0.10 --holdout-fraction 0.10 --seed 0 \
  --epochs 3 --batch-size 32 --max-seq-length 128
```

It draws the calibration and holdout slices before fine-tuning, trains only on the rest, and writes the held-back rows into the export.
`einvoice tier3 build` never re-splits, so a row the model trained on can never reach the calibrator or the default evaluation set.

It ends by printing the torch-to-ONNX divergence on a probe pair, and refuses the export above `EXPORT_TOLERANCE` (1e-4).
A refusal there means the export moved the model (a wrong opset, a traced branch folded into a constant), not a tolerance to widen.
If training runs out of memory, halve `--batch-size` first; `--max-seq-length` bounds the other axis of the same allocation.

The export directory (`export.json`, `model.onnx`, `tokenizer.json`, `calibration.jsonl`, `holdout.jsonl`) is a staging area, not a servable artifact.
Copy it between machines by scp or equivalent; do not add git LFS for it.

### Training on the labelled invoice corpus

The model a canonical deployment ships learns the invoice lines themselves.
Its input is what `labeling bedrock to-corpus` writes (see `labeling/AGENTS.md`): one row per key with `description`, `category`, `source`, `key` and `group`, the near-duplicate group.
Gold's groups and their near-copies are withheld when the items are built, so no gold line reaches this file.
Out-of-scope rows go to a separate file and are not training rows, because tier 3 has no out-of-scope answer.

```bash
python -m training.tier3.train \
  --corpus <data-dir>/slices/corpus-<run>.jsonl \
  --out /tmp/tier3-invoice-export \
  --normalization canonical-v1 \
  --split-by group --min-tokens 1 \
  --calibration-fraction 0.10 --holdout-fraction 0.10 --seed 0 \
  --epochs 3 --batch-size 32 --max-seq-length 48
```

- **`--split-by group`** holds back whole near-duplicate groups, so the calibrator and the holdout never see near-copies of training rows. A corpus with any row lacking a group is refused.
- **`--min-tokens 1`** keeps the one- and two-word lines tier 3 meets in production, which the default floor of three drops.
- **`--max-seq-length 48`**, because the trainer pads every row to the full length and canonical lines are short.

Build with the same normalization (`--normalization canonical-v1`), since the build refuses a mismatch.
The manifest records the split under `training.split_by` and the floor under `training.min_tokens`.
`distilbert-base-multilingual-cased` is the default `--base-model`, and a larger encoder was measured not to pay.

### Step 3: build the servable artifact

`einvoice tier3 build` takes no corpus.
It fits the calibrator on the export's `calibration.jsonl`, copies `holdout.jsonl` into the artifact, records the parity fixture, and validates the export against the current taxonomy and normalization before writing anything.

```bash
python -m einvoice tier3 build \
  --export /tmp/tier3-export \
  --out models/tier3/distilbert-5000
```

```
model tier3-model-79-20260915-273300e0
  79 labels, 1 unreachable
  base model distilbert-base-multilingual-cased, normalization conservative
  written to models/tier3/distilbert-5000
swapping a tier-3 model requires a cache invalidation: einvoice cache invalidate --source-tier tier3 --reason "..."
```

**The build refuses when the export's normalization fingerprint disagrees with its own**, since a model fitted under one normalization and served under another is queried with text it was never shown.

**The version is derived, not assigned**, from the graph and tokenizer digests, the label order, padding, the normalization and taxonomy, the split fractions and seed, the calibration map and the build date: two builds that differ in any of these never share a version.

Commit `manifest.json` and `parity.jsonl` by name; the other three files stay untracked.
Copy the untracked files to every machine that will serve the model: a clone does not carry them.

```bash
git add models/tier3/<name>/manifest.json models/tier3/<name>/parity.jsonl
```

---

## Verifying one

`load_tier3(path, *, taxonomy_version=None, normalization=None, threads=None, top_k=5, verify_parity=True)` in `einvoice/tier3.py` is the only way the cascade loads a model.
`classify-batch`, `classify`, `worker` and `tier3 run` call it with the run's own taxonomy and normalization, and it runs, in order:

1. **`verify_artifacts`**: every declared file present, its sha256 as recorded.
2. **`verify_taxonomy`**: the model's taxonomy version is the run's, since its logit columns mean nothing against another label space.
3. **`verify_normalization`**: the fingerprint this process computes is the one the model was built under.
4. **`verify_parity`**: `parity.jsonl` replayed through the calibrated classifier reproduces each category exactly and each confidence within 1e-4.

A version pin catches a library change; parity catches one that still imports cleanly and answers differently.

Check a new model on the host, then inside the image, which is the cross-platform check that matters:

```bash
python -m einvoice classify-batch \
  --input profiles/example/fixtures/smoke-items.jsonl --output /tmp/smoke-out.jsonl \
  --tier3-model models/tier3/distilbert-5000
```

```bash
docker compose build worker
docker compose run --rm einvoice classify-batch \
  --input /app/fixtures/smoke-items.jsonl --output /tmp/out.jsonl \
  --tier3-model /models/tier3/distilbert-5000
```

`docker compose build worker` builds the `einvoice:dev` image the `einvoice` service runs, which has no build section of its own.
Each run prints the tier it loaded, and a passing load names the real version rather than `stub-tier3`:

```
tier 3: tier3.model tier3-model-79-20260915-273300e0
6 rows written to /tmp/out.jsonl
```

---

## Evaluating one

```bash
python -m einvoice tier3 evaluate \
  --model models/tier3/distilbert-5000 \
  --policy profiles/example/thresholds/v1.yaml \
  --json /tmp/tier3-report.json
```

With no `--corpus` it reads the model's own holdout.
It prints accuracy, macro F1, Brier and ECE, and per band the policy's tau3 with the precision and coverage the model holds at it.
A `--corpus` must not be the file the model was trained on, since every row of it outside the holdout and calibration slices is training data.

**A model trained on the labelled invoice corpus is judged on gold, not on its own holdout.**
The holdout carries the labeller's answers and measures agreement with the labeller; gold carries the annotators'.

```bash
python -m einvoice tier3 evaluate \
  --model models/tier3/<name> \
  --normalization canonical-v1 \
  --policy <pack>/thresholds/<version>.yaml \
  --corpus <data-dir>/gold-<final>.jsonl \
  --allow-uncategorised --min-tokens 1 \
  --json /tmp/tier3-invoice-gold.json
```

Gold marks an out-of-scope line with no category, which the command refuses by row number unless `--allow-uncategorised` is given.
With it, those lines are left out of the scored rows and reported on a line of their own: how many tier 3 answers at the tau3 of the policy's `unknown_value_band` (`standard` in the example policy), or at 0.50 with no `--policy`.
Each of those is a wrong answer the cache would keep, so it is the figure to watch beside precision.
They are counted as given, before the deduplication and token floor the scored rows go through.
`--min-tokens 1` scores the short lines the model was trained on.

**Per-band operating points are read on gold through the cascade, not off this report.**
Tier 3's tau3 in a band is read on what that band's tau1 leaves, so it is chosen together with tier 1's, by `training/operating_points.py score` and `select`; [tier1-model-bundle.md](tier1-model-bundle.md#per-band-operating-points) gives the procedure.
The points are tied to the tier-1 and tier-3 pair they were scored with, so a new tier-3 model needs both commands run again and a new policy version, loaded and promoted as [reference-data-changes.md](reference-data-changes.md#retuning-the-threshold-bands) describes.

**`--tier1-model` and `--tier2-index --embedding-model` add the staged cascade comparison**, what tier 3 adds on the rows that escalate past the earlier tiers:

```bash
python -m einvoice tier3 evaluate \
  --model models/tier3/distilbert-5000 \
  --policy profiles/example/thresholds/v1.yaml \
  --tier1-model models/tier1/svc-cal-80000-20260928-2bf0ee33 \
  --tier2-index models/tier2/minilm-500 \
  --embedding-model models/embedding/minilm-l12-multilingual \
  --json /tmp/tier3-cascade-report.json
```

The tier-1 and tier-2 weights are untracked, so both directories need them beside their committed manifests.
Omit the tier-2 pair to compare a canonical configuration, which runs without tier 2.

---

## Running it

The worker drains `AWAITING_TIER3` as one job in its rotation whenever `EINVOICE_TIER3_MODEL` names a model or `EINVOICE_TIER3_LLM_PROVIDER` selects the LLM tier, in chunks of `EINVOICE_WORKER_TIER3_CHUNK`, taking its turn between the other jobs that have work; no schedule is needed.
With neither set, items wait in `AWAITING_TIER3`.

`einvoice tier3 run` is the same pass for an operator working a backlog by hand:

```bash
python -m einvoice tier3 run --dsn postgresql://... \
  --tier3-model models/tier3/distilbert-5000 \
  --limit 5000 --batch-size 200 --deadline-seconds 3600
```

It claims highest line value first (`ORDER BY line_value DESC NULLS FIRST`) and runs tier 3 alone over what it claims.
An item finishes `DONE` when tier 3's confidence clears its band's tau3 and `LOW_CONFIDENCE` when it does not; tier 3 is terminal.
It refuses with no model configured rather than drain the queue with the placeholder, which would finish every item under a version no model produced.
It takes the taxonomy lock shared, so replicated passes coordinate only through row claims, while a concurrent taxonomy promotion is excluded.

Its last line gives one of four exit reasons:

- **`drained`**: the queue emptied first.
- **`limit`**: `--limit` items were claimed; more may be waiting.
- **`deadline`**: `--deadline-seconds` elapsed mid-drain.
- **`unavailable`**: the LLM tier's deployment could not answer, or the month's spend cap was reached; the unanswered claim went back to `AWAITING_TIER3` with no retry spent, and the command exits 1.

### Its threads

`EINVOICE_TIER3_THREADS` is how many threads the model's runtime may use, in the worker, `tier3 run`, `tier3 build` and `tier3 evaluate`.
Unset, it is 8, or the number of CPUs the process may run on when that is fewer, counting a container's CPU limit (the cgroup quota in `/sys/fs/cgroup/cpu.max`, rounded up) as well as the CPUs it can see; `0` leaves the choice to onnxruntime.
`EINVOICE_EMBEDDING_THREADS` is tier 2's alone, and `export predictions` sets both to its per-process share.

The default is measured, in the deployed image on the 12-core laptop that ran the 15M-line replay, inside Docker Desktop's virtual machine, classifying 3,000 invented descriptions in chunks of 200, twice per setting, with the live replay's worker using about 9 cores of the same machine:

| Threads | Items/s | CPU | Items per CPU-second |
|---:|---:|---:|---:|
| 1 | 54.5 to 54.7 | 99% | 55 |
| 2 | 91.0 | 186% | 49 |
| 4 | 136.7 to 143.1 | 343% | 40 to 41 |
| 6 | 147.3 to 148.9 | 470% | 31 to 32 |
| 8 | 161.0 | 586% | 27 to 28 |
| unset, onnxruntime's choice | 117.5 to 124.8 | 716 to 754% | 16 |

Left to itself, onnxruntime takes a thread per core, which here was both slower and more than twice as costly as 8, because the threads contend with each other and with every other process on the machine.
8 is the fastest setting measured and the only one within 5% of it, so it is the default.
4 gives 87% of that throughput for 59% of the CPU, which is the better choice when a second worker or another tier shares the machine: set `EINVOICE_TIER3_THREADS=4` and run a second worker on the cores it frees.
Under `EINVOICE_WORKER_CPUS`, keep it at or below that cap.
Docker Desktop on macOS hides the CPU's matrix instructions from the container, so on this machine the same model ran at about 500 items/s natively; an x86 server without a virtual machine in between should be measured again before this default is taken as its own.

---

## Deploying one

`compose.yaml` bind-mounts `./models` read-only at `/models`, so a model placed under `./models` on the host (readable by uid 10001) is visible to every container; [container-deployment.md](container-deployment.md#swapping-a-model) covers getting it there and the swap itself.
The `.env` line names a path inside the container:

```
EINVOICE_TIER3_MODEL=/models/tier3/distilbert-5000
```

**A swap must be followed by `einvoice cache invalidate --source-tier tier3`, and nothing does it for you.**
The cache is keyed by normalized description alone and `Tier3Classifier` declares `consumes_context_keys == ()`, so an entry carries no record of which model wrote it, and admission (producing tier and confidence) accepts a stale entry as readily as a fresh one.
Stop the worker first, invalidate, then start it on the new model, so the old model writes no entries after the invalidation has passed.
This is one of four mandatory invalidations: a taxonomy promotion (which performs its own), a tier-1 model swap, a tier-2 index swap and a tier-3 model swap.
A normalization change is not one, since entries are keyed by the normalization's fingerprint.

---

## An LLM as tier 3

`einvoice/llm/`'s `LlmTier3Classifier` puts a Claude model on Microsoft Foundry behind the same `Classifier` port, in place of the fine-tuned model.
It sends the labelling prompt that was measured on gold: the instructions, the categories, and the guideline excerpts and abstain rule the country pack names in its `llm_prompt.yaml`.
Each request carries up to `EINVOICE_TIER3_LLM_LINES_PER_REQUEST` lines, and up to `EINVOICE_TIER3_LLM_CONCURRENCY` requests run at once.
The model answers one category per line, or abstains when the line is not a good or a service.
`einvoice/llm/AGENTS.md` holds the reasoning behind each choice below.

### Why it exists, and what still ships beside it

The fine-tuned tier 3 first measured reached no band's precision target on gold, and tier 2 lowered accuracy under `canonical-v1`.
Both still ship, but they likely add value only once the training data improves, through reviewed lines harvested into `reviewed_examples`.
The LLM gives every line tier 1 does not admit a suggested category that a reviewer can accept or correct.

### Setting up Foundry

1. Deploy a Claude model in a Microsoft Foundry resource in the tax authority's own Azure tenant.
   Claude Haiku 5.5 (`claude-haiku-5-5`) is the documented default; the model and the region are the tax authority's choice.
2. Note the resource's Anthropic endpoint, `https://<resource>.services.ai.azure.com/anthropic/`, and an API key for it.
3. Read the deployment's prices per million tokens, for input, output, cache reads and cache writes, off the tax authority's Azure price sheet.
4. Choose a monthly cap in US dollars.
5. Set the lines below in `.env`, leave `EINVOICE_TIER3_MODEL` unset, and recreate the worker with `docker compose up -d worker`.

| Setting | Default | What it is |
|---|---|---|
| `EINVOICE_TIER3_LLM_PROVIDER` | unset | `foundry`, the only provider; setting it is what turns the tier on |
| `EINVOICE_TIER3_LLM_ENDPOINT` | unset, required | The Foundry resource's base URL, ending in `/anthropic/` |
| `EINVOICE_TIER3_LLM_MODEL` | `claude-haiku-5-5` | The model or deployment name asked |
| `EINVOICE_TIER3_LLM_API_KEY` | unset, required | The deployment's key: a secret, redacted by `config show` and kept out of any committed file |
| `EINVOICE_TIER3_LLM_CONCURRENCY` | `4` | Requests in flight at once, per worker |
| `EINVOICE_TIER3_LLM_LINES_PER_REQUEST` | `50` | Lines in one request, the size gold measured |
| `EINVOICE_TIER3_LLM_EFFORT` | `low` | Thinking effort, `off`, `low`, `medium` or `high`; gold measured `low` |
| `EINVOICE_TIER3_LLM_TIMEOUT_SECONDS` | `120` | Seconds one attempt may wait for its reply |
| `EINVOICE_TIER3_LLM_PRICES` | unset, required | `IN,OUT,CACHE_READ,CACHE_WRITE`, in USD per million tokens |
| `EINVOICE_TIER3_LLM_MONTHLY_CAP_USD` | unset, required | USD the tier may spend in one UTC month, across every replica |

```
EINVOICE_TIER3_LLM_PROVIDER=foundry
EINVOICE_TIER3_LLM_ENDPOINT=https://<resource>.services.ai.azure.com/anthropic/
EINVOICE_TIER3_LLM_API_KEY=<key>
EINVOICE_TIER3_LLM_PRICES=<in>,<out>,<cache read>,<cache write>
EINVOICE_TIER3_LLM_MONTHLY_CAP_USD=<cap>
```

`config show` prints what the worker will read, with the key redacted.

### What leaves the deployment

The tier asks each line's raw description, stripped, rather than the normalized form the cascade keys its cache on, because that is the input gold measured.
Raw text can carry identifiers the canonical form drops, such as names, account numbers or document numbers.
It goes only to the provider `.env` configures, and to no provider while `EINVOICE_TIER3_LLM_PROVIDER` is unset.
Whether the tax authority's lines may go to that provider, under that tenant's terms, is the tax authority's decision to make before setting the variable; this repository does not make it.

### Spend, and what an outage does

Each request reserves its worst-case cost against the month's cap in Postgres before it is sent, and settles to the cost its reply reports, so parallel calls, a restart or a second replica cannot pass the cap.
`einvoice report` shows the month's spend, what is reserved and what is left, under `tier 3 spend`, and the dashboard shows the same figures:

```bash
docker compose run --rm einvoice report --since-hours 24
```

An outage, throttling past the retries, a reached cap, or a reply or spend-store error the tier did not expect never fails a line or sends it to review.
The pass stops, the lines it had claimed go back to `AWAITING_TIER3` with no retry spent, and the worker sleeps before trying again.
A reached cap therefore delays the queue until the next UTC month or a higher `EINVOICE_TIER3_LLM_MONTHLY_CAP_USD`.
`einvoice tier3 run` reports such a pass as `unavailable` and exits 1.
A request that fails after it was sent is settled at its reserved worst case, since it may have been billed; that can carry the month's settled spend past the cap by at most one worst case per request in flight, and `store_budget` says so on stderr.
A failing request also discards the answers its sibling requests in the same pass were paid for, which the worker reuses from memory on its next pass rather than asking again.

### Repeated descriptions

The worker remembers the LLM's answer for each normalized description it has asked, up to 100,000 descriptions, and answers a later carrier of the same description from memory without a call.
That matters because an LLM answer below tau3, which under a policy whose every tau3 is 1.0 is every answer, never enters the cache, so without the memory every carrier of a repeated description would cost its own call.
The memory lives in the worker's process: a restart, or a second replica, asks each description once more.
An answer the tier could not read is not remembered, so it is asked again.

### Long passes and a peer's janitor

A tier-3 pass refreshes the claim time of the lines it holds every minute, and the worker every quarter of its own `--tier3-after-seconds` when that is shorter, so another replica's janitor does not requeue lines whose request is still in flight.
Every replica's `--tier3-after-seconds` must therefore exceed one minute; the default is 30 minutes.

### Which commands run it, and what refuses

Only `einvoice worker` and `einvoice tier3 run` build the LLM tier, because only they hold the database the cap lives in.

- `classify-batch` and `classify` refuse while `EINVOICE_TIER3_LLM_PROVIDER` is set, unless given `--no-tier3`.
- `tier3 evaluate` refuses while it is set; the LLM is measured on gold from labelling runs instead, as "Its operating points" below describes.
- `EINVOICE_TIER3_LLM_PROVIDER` beside `EINVOICE_TIER3_MODEL` or `--tier3-model` refuses the start, since nothing could say which of the two answered.
- A missing or malformed setting refuses the start with `the LLM tier cannot start:` and the setting's name.
- An `EINVOICE_TIER3_LLM_TIMEOUT_SECONDS` whose worst case, with every retry, outlasts a spend reservation's 30 minutes refuses the start and says to lower it.
- A country pack whose LLM prompt files cannot be read refuses the start.

### Its operating points

An answer carries tier 1's confidence for that category when the LLM agrees with tier 1's top answer, and 0 when it does not; an abstention goes to review with nothing accepted, whatever tau3 is.
So tau3 means "accept the LLM's answer when it agrees with tier 1 and tier 1 was at least this sure".

A policy reads each band's tau3 for that score off gold with no model call, from the answers labelling runs already hold, asked with the model, effort, lines per request, excerpts and rule the deployment will run.
It is scored against one tier-1 bundle, under the normalization and intake rules the deployment runs, in a cascade without tier 2, and holds for that bundle alone.
Changing the pack's rule or excerpts after the runs leaves the policy describing a prompt the tier no longer sends.
Where no band reaches its precision target for tau3, every band's tau3 is 1.0: the LLM suggests a category for every line tier 1 does not admit, and a reviewer decides.
[reference-data-changes.md](reference-data-changes.md#retuning-the-threshold-bands) shows the commands that read a new version.

### What a swap is

Changing the model, the effort, the lines per request, the pack's excerpts or its rule changes what the tier answers, and is a tier-3 swap.
Stop the worker, run `einvoice cache invalidate --source-tier tier3`, then start it on the new settings, as [container-deployment.md](container-deployment.md#swapping-a-model) describes.
Each of these changes also moves the operating points, which were read for one configuration.
With the LLM tier configured, a tier-1 swap needs `--source-tier tier3` beside `--source-tier tier1`, since every cached LLM answer carries the old tier 1's confidence.

```bash
docker compose run --rm einvoice cache invalidate --source-tier tier3 --reason "LLM tier model changed"
```

The version each result records, `llm-<provider>-<model>-<hash>-<effort>-l<lines>`, names the provider, the model, a hash of the prompt's fixed opening, which holds the excerpts and the rule, the effort and the lines per request, so every change this section calls a swap moves it.

---

## What the fine-tuned backend does not do

- **It reads the normalized description and nothing else.** The cascade injects tier-1 and tier-2 candidates into tier 3's context under reserved keys (`tiers.py`), and this backend ignores them.
- **It does not follow a taxonomy change on its own.** Its labels are logit columns fixed at training time, so a taxonomy migration must retrain tier 3 as it retrains tier 1 and rebuilds tier 2; see [reference-data-changes.md](reference-data-changes.md).
- **It has no out-of-scope answer.** An out-of-scope line reaching tier 3 gets a category or goes to review.

---

## What a future editor would otherwise undo

- **`Classifier` is the seam any other backend arrives through.**
  Nothing about the cascade, the queue or the value ordering depends on which classifier tier 3 binds to, which is how the LLM tier arrived.
  It carries the category definitions as the labelling guideline excerpts the pack names, because the shipped taxonomy's descriptions equal the category names, and `taxonomy/AGENTS.md` records that such prose must come from the taxonomy steward rather than be synthesized.
- **There is no divergence to record, because the model trains on normalized text.** `training/tier3/train.py` trains on `normalization.apply(example.description)` and `Tier3Classifier` is handed the cascade's normalized description, so a tier-3 answer is a function of the cache key; tier 1's measured 0.0386% divergence comes from its separate cleaning step.
- **Swapping the model must invalidate the cache, with the worker stopped first.** Invalidating while the old model still runs leaves it writing entries the invalidation has already passed. `einvoice tier3 build` prints the reminder as its last line.
- **`build_item_classifier` derives `deferred=False` from the tier tuple.** `defer_when_exhausted` defaults to true only when no configured tier's threshold is `"tau3"`, so a job with tier 3 in its tuple, the worker's tier-3 job and `tier3 run`, never escalates to `AWAITING_TIER3` without a caller having to say so.
- **A tier-3-only pass seeds the earlier tiers' stored predictions.**
  `tier3_once` reads each claimed item's tier-1 and tier-2 predictions and versions from the store and hands them to the cascade, so `TIER1_CANDIDATES_KEY` is filled for the LLM tier, whose confidence depends on it, and no earlier tier's version is overwritten.
- **The parity tolerance is 1e-4, for the same reason tier 2's is.** The graph computes in float32 and onnxruntime's kernels differ across platforms, and the isotonic calibrator can amplify a tiny gap into a large confidence swing at a knot. `DEFAULT_CONFIDENCE_TOLERANCE` in `einvoice/tier3_build.py` matches `tier2_build.py`'s; do not tighten it toward bit-reproducibility.
