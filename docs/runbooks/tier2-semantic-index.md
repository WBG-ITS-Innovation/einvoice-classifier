# Tier-2 Semantic Index

Covers tier 2 as an artifact: what an index is, how to export the embedding model it needs, how to build, evaluate and verify one, how to run a batch through it, and what a swap owes the cache.

**Tier 2 runs in the default configuration and not in a canonical one.**
The country pack's default is the `conservative` normalization with threshold policy v1, and there tier 2 serves the committed index `models/tier2/minilm-500`.
A deployment on the canonical normalization (`canonical-v1`) runs without tier 2: `--no-tier2`, with `EINVOICE_TIER2_INDEX` and `EINVOICE_EMBEDDING_MODEL` unset, because an index built on labelled invoice lines lowered accuracy on gold when it was measured end to end.
Switching is a procedure in [reference-data-changes.md](reference-data-changes.md#switching-to-the-canonical-normalization).

Tier 2 is semantic retrieval rather than a trained classifier.
An index holds vectors for labelled example descriptions; a query is encoded with the same model and scored by the share of the retrieved similarity each category accounts for.
Adding a labelled example means encoding it and rebuilding the index, not retraining anything.
The format rhymes with the tier-1 bundle's ([tier1-model-bundle.md](tier1-model-bundle.md)): a manifest that pins identity, a fixture replayed at load, a version derived rather than assigned, and a cache invalidation the operator owes on a swap.

---

## The index in service

`models/tier2/minilm-500` holds `tier2-index-30129-20260911-e49b1db9`: 30,129 examples over 79 categories of procurement-corpus text, under `conservative`, against taxonomy v1, embedded with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`models/embedding/minilm-l12-multilingual`).

On its own 3,767-row holdout it scores accuracy 0.4101 and macro F1 0.3912, with an expected calibration error of 0.0148, and precision rises with tau2 from 0.6586 at the `low` band to 0.9021 at `critical`.
Behind the tier-1 bundle at the `standard` band it adds 7.7 points of coverage at answers right 73.4% of the time, a little below tier 1's own 80.4%.
These figures are procurement text, not invoice traffic, and say nothing about how the index answers an invoice line.

---

## What an index is

An index is a directory holding five files.
The manifest declares a sha256 for each of the other four, so a file that changed since the build is refused at load rather than served.

| File | Format | What it is for |
|---|---|---|
| `embeddings.npy` | numpy array | The `example_count` by `dimension` matrix of L2-normalized example vectors. Untracked. |
| `examples.jsonl` | JSON Lines | One row per indexed example: its normalized description, its category id, and where the label came from. Untracked. |
| `holdout.jsonl` | JSON Lines | The slice held back from the index, which `einvoice tier2 evaluate` reads when no `--corpus` is given. Untracked. |
| `manifest.json` | JSON | Schema, name, version, taxonomy version, the embedding model's id and digest, the dimension, the normalization and its fingerprint, the category list and its unreachable ids, the scoring parameters, the calibrator's knots, library versions, the split counts, and a sha256 per artifact. Tracked. |
| `parity.jsonl` | JSON Lines | Recorded answers (200 by default), each a normalized description with the category and confidence the index answered at build time. Tracked. |

`einvoice/indexes.py` defines the format and every refusal a load makes; `einvoice/tier2_build.py` is its only writer; `einvoice/tier2.py` holds `Tier2IndexClassifier` and `load_tier2`, which the cascade calls.
`.gitignore`'s `models/tier2/*/*` rule keeps the three untracked files out of git, so a clone carries only the manifest and the fixture.

**The manifest makes three facts checkable that the vectors cannot state:**

- **Which embedding model produced the vectors.** It records the model id and the exported artifact's digest. A similarity between vectors from two models is a well-formed number with no meaning.
- **Which normalization the text was under.** It carries `normalization_fingerprint`, which a run recomputes and compares.
- **Which taxonomy the labels point into.** It carries `taxonomy_version`, and a load refuses a run configured for another.

---

## Exporting an embedding model

The runtime encodes with `onnxruntime` and `tokenizers` alone.
Exporting the model to ONNX is the one step that needs torch, `transformers` and `sentence-transformers`, and it runs once on the training side.

```bash
python -m training.tier2.export \
  --model-id sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --out models/embedding/minilm-l12-multilingual
```

The output directory must be empty; the export refuses to write over an artifact something may already be serving.
It writes `model.onnx`, `tokenizer.json`, a `manifest.json` (model id, dimension, max sequence length, pooling rule, query and passage prefixes, pad token, a digest per artifact) and `probes.jsonl`, a fixture of recorded vectors replayed at load.
Only `manifest.json` and `probes.jsonl` are committed; `.gitignore`'s `models/embedding/*/*` rule matches the rest.
A model that wants asymmetric prefixes carries them on its manifest, so they travel with the artifact: `intfloat/multilingual-e5-base` exports with `query: ` and `passage: `, MiniLM with neither.
The export is deterministic for a given model id and library set.

---

## Building an index

### Step 1: extract a labelled corpus

`data/procurement.csv` is not shaped the way its name suggests: it is `\x01`-delimited and carries no category column, and the label is a join of `clase_unspsc` against `data/procurement-categories.xlsx`'s `match-6-digitos` sheet.
`training/AGENTS.md` describes the file; `training.procurement_corpus` extracts it the same way for tiers 1, 2 and 3:

```bash
python -m training.procurement_corpus --out /tmp/tier2-corpus.jsonl --max-per-category 500
```

It prints the crosswalk size, then how many rows the join, the preparation and the cap each dropped:

```
crosswalk: 1977 classes over 79 categories
export 3468000 rows: dropped 0 whose class maps to no category, 0 carrying no text; 3468000 remain, 258 of them from descripcion_articulo
prepared 3468000 rows: dropped 1058712 under a text carrying more than one category, 147920 too short after cleaning, 545258 repeating a text already kept; 1716110 remain
capped at 500 per category: 37663 rows
wrote 37663 rows over 79 categories to /tmp/tier2-corpus.jsonl
```

**Check that the join drops nothing.** A partial join shrinks the corpus silently, and the build would report a smaller example count that nothing flags.

The description is `descripcion_usuario`, falling back to `descripcion_articulo` where it is empty, the same rule tier-1 training uses.
The label is the taxonomy's own id (`alimentos`), not the `COD_CATEGORIA_PROP` source code, so the build passes `--label-kind id`.
`terrenos_edificios_estructuras_y_vias` has no UNSPSC class in the crosswalk, so no index built from this corpus can retrieve it; the build records it under `unreachable_category_ids`.

**The preparation decides which rows are kept, never what is encoded.**
The extraction drops a text carrying more than one category, a text under three tokens after `clean_text`, and a repeated `(text, category)` pair, the same exclusions tier-1 training makes, and caps per category only afterwards, since a cap drawn first fills a quota with rows the preparation then removes.
The index still encodes the cascade's own normalized description: `clean_text` strips to ASCII and would hand a multilingual encoder text unlike anything it saw in pretraining.

### Step 2: build

```bash
EINVOICE_EMBEDDING_THREADS=12 python -m einvoice tier2 build \
  --corpus /tmp/tier2-corpus.jsonl \
  --out models/tier2/minilm-500 \
  --embedding-model models/embedding/minilm-l12-multilingual \
  --label-kind id
```

```
corpus 37663 rows: dropped 0 under a text carrying more than one category, 0 under 3 tokens after cleaning, 0 repeating a text already kept for their category; 37663 remain
index tier2-index-30129-20260911-e49b1db9
  30129 examples over 79 categories
  1 categories unreachable
  embedding sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, normalization conservative
  0 categories with no calibration rows, 0 with no holdout rows
  written to models/tier2/minilm-500
swapping an index requires a cache invalidation: einvoice cache invalidate --source-tier tier2 --reason "..."
```

The build runs the same preparation again, since it cannot assume its input was prepared, and on an extracted corpus finds nothing to drop.
`--embedding-model` falls back to `EINVOICE_EMBEDDING_MODEL`, and the build refuses with neither.

**The index is a sample of the corpus, not the corpus.**
`--max-per-category` (500 by default, 0 for no cap) caps each category's examples, drawn with the build's seeded RNG.
Retrieval scores a query by each category's share of similarity among the top 25 neighbours (`--top-n`), so a category holding a hundred times more examples than another biases every borderline query toward it.
The cap also bounds the encode: the uncapped 1.7 million prepared rows would take hours to encode for an index that answers no better.

**The version is derived, not assigned.**
`_version` in `einvoice/tier2_build.py` hashes the schema, the embedding model's digest, the normalization fingerprint, the taxonomy version, the scoring parameters, the split fractions and seed, the vectors' own bytes, every label in order, the calibrator's knots and the build date, into a name shaped `tier2-index-<examples>-<date>-<digest>`.

Commit `manifest.json` and `parity.jsonl` by name; the other three files stay untracked.
Copy the untracked files to every machine that will serve the index: a clone does not carry them.

### The split the builder owns

The builder draws three disjoint slices from the capped corpus and indexes only the first.
The calibration slice (`--calibration-fraction`, 0.10) fits the isotonic calibrator; the holdout (`--holdout-fraction`, 0.10) is written to `holdout.jsonl`.

**Do not "fix" the builder to index every example it was given.**
A query drawn from the index retrieves its own row at similarity 1.0, so evaluating on indexed rows measures the lookup rather than the retrieval, and an index built over the whole corpus has no honest evaluation set left.

The split is drawn by whole `(category, normalized text)` groups, so an exact duplicate cannot sit in both the index and the holdout.
A group larger than about twice a slice's target is never drawn.
The per-category cap keeps groups small enough that this never fires on the procurement corpus; a build on a heavily skewed corpus without a cap should check that it does not.

---

## Evaluating one

```bash
EINVOICE_EMBEDDING_THREADS=12 python -m einvoice tier2 evaluate \
  --index models/tier2/minilm-500 \
  --embedding-model models/embedding/minilm-l12-multilingual \
  --policy profiles/example/thresholds/v1.yaml \
  --json /tmp/eval-minilm-500.json
```

```
index tier2-index-30129-20260911-e49b1db9 on 3767 rows from the index's own held-out slice
  accuracy 0.4101  macro F1 0.3912
  answered 3767/3767
  Brier 0.1848  ECE 0.0148
  band low              tau2 0.45  precision 0.6586  coverage 0.4035
  band standard         tau2 0.60  precision 0.8252  coverage 0.1580
  band high             tau2 0.75  precision 0.8433  coverage 0.1338
  band critical         tau2 0.82  precision 0.9021  coverage 0.0895
report written to /tmp/eval-minilm-500.json
```

With no `--corpus` it reads the index's own holdout.
Pass `--corpus` to compare two index versions on the same rows, which is what deciding between them needs; the file goes through the same preparation as a build, and the command prints the same accounting line.

**Per-band operating points.**
Each band row reads the policy's tau2 against the evaluation rows: coverage is the share answered at or above it, precision the share of those answers that are right.
Precision should rise and coverage fall monotonically with tau2, and the ECE should stay small, since a band structure over an uncalibrated score cannot be reasoned about.
Tier 2's taus are the starting policy's, carried into each later version unchanged; `training/operating_points.py` chooses tier 1's and tier 3's, not tier 2's.
Choosing new tau2 values from this report is a threshold-policy change: [reference-data-changes.md](reference-data-changes.md#retuning-the-threshold-bands).

**`--tier1-model` adds the two-tier comparison**: how many rows tier 1 alone gets right at the band's tau1, how many escalate past it, and how many of those tier 2 recovers and recovers correctly.

```bash
python -m einvoice tier2 evaluate \
  --index models/tier2/minilm-500 \
  --embedding-model models/embedding/minilm-l12-multilingual \
  --tier1-model models/tier1/svc-cal-80000-20260928-2bf0ee33 \
  --json /tmp/cascade.json
```

The tier-1 bundle's `pipeline.joblib` is untracked, so point `--tier1-model` at a directory that holds it beside the committed manifest.
Tier 1 was trained on the same `data/procurement.csv`, and its overlap with this holdout is unmeasured, so read the comparison as evidence that tier 2 contributes, not as the size of its contribution.

**Four limits on what a holdout figure means:**

- **It is procurement text.** Nothing measured on the procurement corpus estimates accuracy on invoice lines; `training/AGENTS.md` records how far apart the corpora are.
- **The labels arrive through a UNSPSC-class join.** A class mapped to the wrong category propagates to every row carrying it, invisibly to build and evaluation alike.
- **The cap flattens the corpus**, so neither the index nor the holdout reflects the raw frequency profile.
- **The holdout excludes what real traffic contains**: no description under three tokens, no contradictory text, no repeated pair.

---

## Verifying one

`load_tier2(index_path, embedding_model_path, *, taxonomy_version=None, normalization=None, threads=None, top_k=5, verify_parity=True)` in `einvoice/tier2.py` is the only way the cascade loads an index.
`classify-batch`, `classify` and `worker` call it with the run's own taxonomy and normalization, so every check runs on every run, in this order:

1. **`verify_artifacts`** on the index: every declared file present, its sha256 as recorded.
2. **`verify_taxonomy`**: the index's taxonomy version is the run's.
3. **`verify_normalization`**: the fingerprint this process computes is the one the index was built under.
4. **`verify_artifacts`** on the embedding model: `model.onnx` and `tokenizer.json` present and intact, which catches a 470 MB graph that copied short.
5. **`verify_embedding_model`**: the loaded model's dimension and digest are the ones the index records.
6. **`verify_probes`**: `probes.jsonl` replayed through the encoder reproduces the recorded vectors within a cosine tolerance, which catches a runtime computing different vectors from the same files.
7. **`verify_parity`**: `parity.jsonl` replayed through the calibrated classifier reproduces each category exactly and each confidence within the manifest's tolerance.

Index checks raise `IndexBundleError` (`einvoice/indexes.py`), embedding checks `EmbeddingError` (`einvoice/embeddings.py`).
A version pin catches a library change; probes and parity catch a library change that still imports cleanly and answers differently.
`verify_parity=False` exists for diagnosing a parity failure in Python and is not exposed by the CLI; `verify_probes` has no bypass.

**The parity tolerance is 1e-4 and must stay well above bit-reproducibility.**
The encoder computes in float32 and onnxruntime's kernels differ across operating systems and processors, so an index built on one machine reproduces a confidence closely in another, never to the bit; the widest gap measured between a macOS build host and the Linux image was 1.4e-6.
A tolerance tight enough to refuse that refuses the image itself; the category is still compared exactly.

---

## Running a batch with one

```bash
python -m einvoice classify-batch \
  --input profiles/example/fixtures/demo-landing.jsonl \
  --output /tmp/demo-run1.csv \
  --tier2-index models/tier2/minilm-500 \
  --embedding-model models/embedding/minilm-l12-multilingual \
  --tier1-confidence 0.0,0.5 \
  --no-tier3
```

`--tier1-confidence 0.0,0.5` keeps the tier-1 placeholder below every tau1, so every item reaches tier 2 and the run measures tier 2 rather than the stub.

```
tier 1: stub-tier1 stub-tier1-1
tier 2: tier2.index tier2-index-30129-20260911-e49b1db9
tier 3: off
10 rows written to /tmp/demo-run1.csv
normalization: conservative   cache: read_write   entries: 2
```

The `tier 2:` line names the index that loaded; a placeholder run reads `stub-tier2`.
Each row tier 2 touched also names the index version in its `model_versions` column.
The run is deterministic: the same command into a second path writes a byte-identical file.

**Selecting the index.**
`--tier2-index` (or `EINVOICE_TIER2_INDEX`) names the index directory and needs `--embedding-model` (or `EINVOICE_EMBEDDING_MODEL`) beside it, since one embedding model serves many indexes.
With the index set and the model unset, the run refuses at startup; with the model set and the index unset, nothing is named and the run silently uses the tier-2 placeholder.
A typed `--tier2-index` together with `--no-tier2` is refused as contradictory, but `--no-tier2` wins over an index that came from `EINVOICE_TIER2_INDEX`, which is how a host that sets the variable runs tier 1 alone.

---

## Deploying one

`compose.yaml` bind-mounts `./models` read-only at `/models`, so an index and its embedding model placed under `./models` on the host (readable by uid 10001) are visible to every container; [container-deployment.md](container-deployment.md#swapping-a-model) covers getting them there and the swap itself.
Tier 2 needs both artifacts: the index directory (about 49 MB) and the embedding model directory (about 490 MB), neither of whose large files a clone carries.
The two `.env` lines name paths inside the container:

```
EINVOICE_TIER2_INDEX=/models/tier2/minilm-500
EINVOICE_EMBEDDING_MODEL=/models/embedding/minilm-l12-multilingual
```

**A swap must be followed by `einvoice cache invalidate --source-tier tier2`, and nothing does it for you.**
The cache is keyed by normalized description alone and `Tier2IndexClassifier` declares `consumes_context_keys == ()`, so an entry carries no record of which index wrote it, and admission (producing tier and confidence) accepts a stale entry as readily as a fresh one.
Skipped, the pipeline serves the previous index's answers, or the placeholder's, for the 85-90% of traffic the cache carries, reported as ordinary cache hits.
Stop the worker before invalidating, so that the old index writes no entries after the invalidation has passed.

There are four mandatory invalidations, and only the first runs on its own:

| What changed | Who invalidates |
|---|---|
| A taxonomy promotion | `einvoice taxonomy promote`, unless `--no-cache-invalidation` is passed |
| The tier-1 model | The operator, with `--source-tier tier1` |
| The tier-2 index | The operator, with `--source-tier tier2` |
| The tier-3 model | The operator, with `--source-tier tier3` |

A normalization change is not one: entries are keyed by the normalization's fingerprint, so a different normalization never reads them.

---

## What a mismatch looks like

Each refusal fires at load, before anything is classified, and names what disagreed.

```
$ python -m einvoice classify-batch --input profiles/example/fixtures/smoke-items.jsonl --output /tmp/x.csv \
    --tier2-index models/tier2/minilm-500 --embedding-model models/embedding/e5-base-multilingual
einvoice.indexes.IndexBundleError: this index holds 384-dimensional vectors, the embedding model produces 768
```

```
$ EINVOICE_NORMALIZATION=aggressive python -m einvoice classify-batch \
    --input profiles/example/fixtures/smoke-items.jsonl --output /tmp/x.csv \
    --tier2-index models/tier2/minilm-500 --embedding-model models/embedding/minilm-l12-multilingual
einvoice.indexes.IndexBundleError: the normalization has changed since this index was built (conservative): the vectors were encoded from 8432525e08c269b45b2a99420cc7f7fd88724a47d949243b7a4552e7f8789b7b, this process computes 218bf6332b19e0a0ed30737e8da07ae1f5d1c15c799452bd05bf468df3f99c76
```

```
$ printf '\0' >> models/tier2/minilm-500/embeddings.npy
$ python -m einvoice classify-batch --input profiles/example/fixtures/smoke-items.jsonl --output /tmp/x.csv \
    --tier2-index models/tier2/minilm-500 --embedding-model models/embedding/minilm-l12-multilingual
einvoice.indexes.IndexBundleError: embeddings.npy does not match the manifest: expected 278541d24b5c7716cf7bf0f5ef98d3899bf8fe8cba53bebc12af7431b9bc88d7, got 96d43ec6f15e6c4c8369bb69e79bba1b7b51195b378108790b30e8b15da18367
```

`classify-batch` and `classify` surface these as a Python traceback ending in the line shown, exiting 1; `tier2 build` and `tier2 evaluate` print the message alone.

---

## What is deliberately absent

- **No registry and no promotion.** An index is selected by filesystem path; there is no `einvoice tier2 promote`. Self-service tier-2 retraining was descoped by decision.
- **No automated rebuild.** Nothing rebuilds an index when the labelled corpus grows.
- **No corpus reader over `reviewed_examples`.** `einvoice/corpus.py` reads files; building from the corrections `review harvest` collects needs an `ItemStore` read method that does not exist.
- **No approximate-nearest-neighbour index.** Retrieval is one matrix product against the whole index, under a millisecond at 30,129 by 384 against a 4.4 ms encode. Revisit only with a measurement showing retrieval is the bottleneck.
- **No fine-tuning of the embedding model**, and **no BM25 or lexical hybrid**.

---

## What a future editor would otherwise undo

- **The index is built and queried from the same normalized text, so there is no divergence to record.** `build_index` encodes `normalization.apply(example.description)` and `Tier2IndexClassifier` encodes `ctx.normalized`, so a tier-2 answer is a function of the cache key with nothing in between. Tier 1 has a measured 0.0386% divergence only because its weights were fitted to `clean_text(raw)`; do not open the same gap here with a second cleaning step before encoding.
- **Preparation selects rows; normalization decides what is encoded.** `prepare_examples` keys its exclusions on `clean_text`, the key tier-1 training uses, and `cap_per_category` runs after it, never before.
- **An index's version is derived, and the calibrator is in the hash**, because it decides every confidence a load serves: two indexes that answer differently at the same retrieval share must not share a version.
- **The parity fixture is recorded against the calibrated classifier.** `build_index` writes the manifest three times, and the calibrator has to be on it before the fixture is recorded, or every load disagrees with the fixture by exactly the calibration. `test_parity_is_recorded_against_the_calibrated_classifier` holds it.
- **`classify_batch`'s chunk has to enclose the retrieval product, not just the encode.** `queries @ self._vectors.T` is one row per query against every indexed vector, so hoisting it out of the `ENCODE_BATCH` loop asks for `batch x example_count` floats at once: 400 MB against 51 MB on a 50,000-example index with a 2,000-item batch, terabytes against a corpus-sized one. `test_the_similarity_matrix_is_bounded_by_the_chunk_and_not_by_the_batch` pins the similarity shapes, because a test watching only the encoder passes against the half-fix.
- **`--tier2-index` takes no argparse default; `_tier2_selection` in `einvoice/cli/common.py` reads `EINVOICE_TIER2_INDEX` itself.** That is what lets `--no-tier2` win over the variable but refuse a typed flag. Moving the default onto the parser, which reads like a tidy-up, makes `--no-tier2` unusable on any host that sets the variable.
- **Apportion a share by dividing by the apportioned total.** A category holding every retrieved neighbour has to score exactly 1; dividing by a second sum over the float32 weights gives 1 give or take 6e-8, and the calibrator has knots 3e-9 apart carrying 0.018 of confidence, so two machines once served 1.0 against 0.981 for the same text. The same amplification is why a calibrator fitted on a corpus whose neighbourhoods are all unanimous is fitting noise: such a corpus yields one distinct score and `_fit_isotonic` declines, which is a refusal to read as working.
