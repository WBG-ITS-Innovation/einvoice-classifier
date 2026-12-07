# Export the system's predictions to a file

`einvoice export predictions` classifies a corpus, or the gold set, and writes one row per line with what every stage of the cascade said about it.
It is the deliverable for readers who need the predictions as data rather than a database: an economist working in R, for instance.
Each run writes three files into its own directory: the gzip-compressed CSV, `manifest.json` and `CODEBOOK.md`.
The codebook is written for a reader who is not an engineer, and is generated from the same column definitions the file is written from, so the two cannot disagree.

## What a row holds

One row per non-blank input line, in input order:

- the line's position in the input, its text as written, and its normalized text with the normalization's name;
- the value band and policy whose thresholds applied;
- the intake rule that matched, and whether it assigned a category or ended the line out of scope;
- whether the line was numeric only;
- whether the cache was asked, whether it served the line, and which tier wrote the entry it served;
- per tier: the first and second category with their confidences, the tier's threshold for the line, whether the confidence cleared it, whether the tier was asked while deciding or only afterwards, whether its answer is the final one, and the model version;
- the final category, its confidence, the deciding stage and the status;
- for the gold set, the human label, the out-of-scope reason and the tune or test half;
- the intake-rules and taxonomy versions, and the run id.

Tier 2 is never part of an export: the canonical deployment does not run it.
Neither is the LLM tier 3, which the command refuses, so an export makes no remote model call and spends nothing.

## The two modes

`--mode as-decided`, the default, records exactly what the cascade did: a line stops at the first stage that decides it, so a line tier 1 decided has no tier-3 columns.
`--mode full-trace` then asks every tier the cascade did not ask about each line that reached the tiers, cache hits included, and writes those answers with `tierN_scored` set to `trace`.
A trace answer never changes a decision: the trace runs on a part's results after the cascade has produced them, and `test_the_full_trace_adds_answers_and_changes_no_decision` compares the decision columns of the two modes row by row.
Intake-rule and numeric lines get no tier answer in either mode, since no model ever reads them.

The cost of the full trace is tier 3 on every line that reaches the tiers instead of only on those tier 1 left: on the consumption corpus about 8.9 million lines rather than 4.9 million.

## Running an export

Run it in the configuration the deployment runs: the policy, normalization and intake rules it uses, and the tier-1 bundle and tier-3 model that policy was measured on.
Write the output under `data/` of the main checkout, which git ignores; the command refuses a destination inside a working tree that git would track, because every row carries taxpayer text.

The gold set, with its halves:

```bash
python -m einvoice export predictions \
    --gold <data-dir>/gold.jsonl --gold-split <data-dir>/gold-split.json \
    --out data/exports/<date>/gold --name gold-predictions --mode full-trace \
    --policy <pack>/thresholds/<version>.yaml --normalization canonical-v1 \
    --intake-rules <pack>/intake_rules/<version>.yaml \
    --tier1-model <tier-1 bundle> --tier3-model <tier-3 model>
```

A corpus is the same command with `--corpus <file>` in place of the two gold flags, and `--sample-fraction F --sample-seed N` draws a deterministic sample of its records.

**A sample cannot be cut out of the full corpus's file.**
Its categories and confidences would match, since both tiers read only the normalized text, but its cache columns would not: a line whose normalized sibling sits outside the sample is a cache hit in the full corpus and a tier-1 decision in the sample, which moves `cache_hit`, `decided_by` and `tier1_scored`.
A sample is cheap enough to run on its own.

**A gold export reproduces its policy's own figures**, which is the check that the export runs the cascade as the policy was measured: the lines reaching the tiers, and tier 1's admitted lines and precision on the test half, should match what the policy's description records.

## Pausing and resuming

A run can be stopped at any moment, with Ctrl-C or `kill`, and resumed by repeating the identical command; a laptop going to sleep only suspends it.
It writes its output in parts of `--part-rows` lines (51,200 by default), each part atomically, with a checkpoint after each one, so a stop loses at most the part in flight: about a minute in full trace.

What makes a resumed run's files byte-identical to an uninterrupted run's:

- **The cache is rebuilt, not restarted.** The cache is in memory, so each part also writes a journal of the entries it put; a resume replays the journals before going on. Without that, every line whose sibling came before the stop would be re-scored rather than served, and the cache columns would differ.
- **The cache counters are restored** from the checkpoint, so the manifest reports the run's totals rather than the last session's.
- **Every chunk is scored the same way either way.** The cascade is given one chunk of 512 lines at a time, counted from the start of its part, so a batch the ONNX model sees never straddles a stop.
- **Nothing in the manifest or the codebook depends on the clock.** The run id is a digest of the settings; when each session started and stopped is in `run-log.jsonl`, which is not part of the delivery.
- **Nothing in the manifest or the codebook depends on the machine.** Every input file is recorded relative to the root of the git working tree that holds it, so `data/ITEMS.csv` rather than a home directory, and a file outside any working tree by its name alone; its checksum is what identifies it. The same export run from two checkouts in different places writes the same files and the same run id.

A resume refuses, naming what differs, when the settings, the input file or a model changed since the run began, and refuses when a part on disk no longer matches its checksum.
A run already finished is never overwritten; a second process exporting into the same directory is refused while the first is alive.
`test_a_run_stopped_anywhere_resumes_to_the_same_files` stops a run inside a part, between a part and its checkpoint, and during the final assembly, and compares the resumed files with an uninterrupted run's.

## Using several cores

`--workers N` scores in N worker processes instead of one, and writes the same files byte for byte, manifest included: the output depends on neither `--workers` nor `--worker-threads`, so a run may be resumed with a different number of workers than it started with.
`--worker-threads` sets each worker's ONNX threads and defaults to the machine's cores divided by `--workers`.
Each worker loads its own copy of both models, about 0.65 GB of memory each.

Workers score chunks of 512 lines; the coordinating process reads the input, predicts the cache entries each chunk will start from, commits the chunks in input order and writes the parts.
Only the coordinator writes the cache, by replaying each chunk's puts in input order, so read-write caching gives exactly the answers of one process.
A chunk whose prediction turns out wrong is recomputed by the coordinator from the real cache; the manifest's `chunks` reports how many were scored and recomputed, and each part's line in `run-log.jsonl` its `recomputed_chunks`.
A prediction can be wrong only after tier 3 decides a line whose description comes back later in the same part, so on the canonical policy it is close to never.

A killed export takes its workers with it: each worker exits within a second of its parent.

## Reading the file

The CSV is UTF-8 without a byte-order mark, with `\n` line endings, a header, every text value quoted and a missing value written as an empty unquoted field.
That is the shape readr and data.table read without guessing, and the codebook prints both calls with every column's type.
Two things in the corpus need the options it gives: about 400,000 descriptions start or end with spaces, which `trim_ws = FALSE` keeps, and a description can read `NA`, which `na = ""` keeps as text.
About 82,000 descriptions contain a line break; quoting carries them.

The gzip file and every part are written with a zero timestamp and no file name in their headers, so the same rows always compress to the same bytes and the manifest's checksum is reproducible.

## Measured

On one Apple-silicon laptop, natively rather than in capped containers:

| Run | Lines | Mode | Time | Compressed size |
|---|---:|---|---:|---:|
| the gold set | 2,996 | full trace | 9 s | 0.3 MB |
| first 102,400 corpus records | 102,400 | full trace | 112 s | 6.1 MB |

That is about 930 lines a second in full trace, so the whole corpus takes about four and a half hours and compresses to about 0.9 GB.

A one-million-line sample of the corpus in full trace, on the same laptop (12 cores: 8 performance, 4 efficiency), from the first session event to the last part:

| `--workers` | ONNX threads each | Lines/s | Speed-up |
|---:|---:|---:|---:|
| 1, before parallel scoring existed | 8 | 1,056 | 1.00x |
| 4 | 3 | 1,856 | 1.76x |
| 4 | 2 | 1,994 | 1.89x |
| 6 | 2 | 2,095 | 1.98x |
| 8 | 1 | 1,920 | 1.82x |
| 10 | 1 | 1,986 | 1.88x |
| 12 | 1 | 1,958 | 1.85x |

Every run wrote the same file byte for byte and recomputed none of its 1,940 chunks.
`--workers 6` is the one to use here; the whole corpus at that rate takes about two hours.

The ceiling is the tier-3 model, not the export.
It is about 92% of a worker's time, and the bare model, timed outside the export in concurrent processes, tops out at about 1,300 texts a second for the whole machine however its processes and threads are mixed: one process with 8 threads reaches 809, eight with one thread each 1,280, twelve 1,296.
A single process already used about two thirds of that, which is why more workers stop helping at about twice the speed.
Going faster needs less tier-3 work per line, a smaller or quantized model for instance, and that changes the answers, so it is a new model rather than a setting.

Measure on mains power with a charger that sustains full load: on a 20 W charger at low battery the same laptop ran a third as fast, which only the run log's per-part times show.
