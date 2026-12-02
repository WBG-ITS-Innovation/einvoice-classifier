# einvoice/export/ - the predictions file for an analyst

`einvoice export predictions` and what it writes.
The procedure, the measured figures and the pause-and-resume instructions are in `docs/runbooks/predictions-export.md`; this guide carries the rules for editing the code.

| Module | Responsibility |
|---|---|
| `inputs.py` | The two sources: the consumption extract, numbered by record and optionally sampled with the replay pilot's draw, and a gold-set JSONL with its halves |
| `columns.py` | `Column`, `columns()`, `row()` - the published layout, one definition per column with its type and its meaning |
| `trace.py` | `Mode` and `trace`: the full trace's extra tier answers, asked after the cascade decided |
| `journal.py` | `JournaledCache`, a `Cache` adapter that records every put and invalidation so a resume can rebuild it |
| `run.py` | `Export`: parts, checkpoint, resume, the final assembly and the manifest |
| `speculation.py` | `Speculation`: predicts each chunk's starting cache, hands chunks to the workers, commits them in input order and recomputes any it predicted wrong |
| `engine.py` | `Engine`, what one process needs to score a chunk, and the two `Workers`: `InProcess` and the spawned `Pool` |
| `answers.py` | `Answered`, `Abstaining`, `Asked`: classifiers that replay prescored answers, abstain, or record what they were asked, for the simulation |
| `codebook.py` | `CODEBOOK.md`, rendered from the columns, the policy and the taxonomy |

**A column's meaning lives once, in `columns.py`, and the codebook prints it.**
Add or rename a column there and the codebook, the manifest's column list and the R type string follow; never document a column in the codebook's prose instead.
A layout change is a format change: give `run.FORMAT` a new version, because an analyst's script reads columns by name and type.

**The full trace must never touch a decision.**
`trace` runs on a part's results after `classify_many` returned them, writes into its own dictionary and builds no `ClassificationResult`; the decision columns of the two modes are compared row by row by a test.
A trace answer feeds a later tier's candidates the way a cascade answer would, so tier 3 sees tier 1's trace answer on a cache hit.

**Resuming has to rebuild everything a part's answers depend on, not only skip the rows already written.**
Three things carry over from one part to the next: the cache, its counters and the position in the input.
The cache is in memory, so each part writes a journal of its puts beside its rows and a resume replays every journal; the counters are in the checkpoint; the position is the last record number, and the input is re-read from its start, because a sample's draw has to consume one random number per record to reach the same state.
Leave any of them out and a resumed run answers differently from an uninterrupted one, and `test_a_run_stopped_anywhere_resumes_to_the_same_files` fails only because its corpus has a cache hit across a part boundary, which `test_the_resume_test_needs_a_cache_hit_across_a_part_boundary` pins.

**A part is the unit of writing, and a chunk of it is the unit of scoring.**
The cascade is handed one chunk of `CHUNK_ROWS` (512) records at a time, counted from the start of its part, and the full trace asks its extra tiers over the same chunk.
That is what the single-process export did before it ran in parallel, and the batches the ONNX tier sees are still the same in every run, interrupted or not, at any `--workers`.
That matters because the tier-3 model is not batch-invariant: measured on the canonical model, a text's logits move by up to 2.5e-5 with the other texts in its batch, which reaches the sixth decimal the file prints.
Tier 1 is batch-invariant, bit for bit (measured), and the ONNX thread count changes nothing either (measured), which is why `--workers` and `--worker-threads` are not settings a resume must match, while `--part-rows` is.

**A chunk's answers depend on nothing but its records and the cache it starts from, and the parallel run is built on that.**
The only state one chunk hands the next is the cache, and a chunk reads only the entries for its own normalized descriptions.
So the coordinator predicts those entries, hands the chunk with them to a worker, and on committing it in input order compares the prediction with the real cache, recomputing the chunk itself on any difference.
Workers never write the shared cache: each returns its chunk's journal, and the coordinator replays the journals in input order, which is why read-write caching stays exactly what one process would do.

**The prediction is a simulation that assumes tier 3 never accepts.**
Workers prescore tier 1 for every line that reaches the tiers, the coordinator runs the real cascade over the part with those answers and every later tier abstaining (`Answered`, `Abstaining`), and the entries each chunk looked up first are its prediction.
It is wrong only after tier 3 decides a line whose description comes back later in the same part, and tier 3 decides about 50 lines in a million on the canonical policy.
A misprediction costs time, never correctness: the verification is exact, and `test_the_recompute_test_needs_a_misprediction_that_changes_rows` shows the test corpus has one that would change rows if it went unverified.
A tier-1 answer the prescore missed raises `AnswerMissing`, a `TierUnavailable`, so it stops the run rather than failing one row.

**A prediction is defined from the real cache at the start of its part, so the recompute count is a fact about the data.**
The next part is simulated before this one commits, on top of this one's simulation; if this part's real puts differ from its simulated ones, the next part is simulated again from the real cache and only the chunks whose prediction changed are handed out again.
A resume starts from the real cache by construction, so a resumed run, an uninterrupted one and every `--workers` recompute the same chunks, and the manifest's `chunks` and the run log's `recomputed_chunks` can be compared across them; `test_a_resumed_run_recomputes_the_chunks_an_uninterrupted_one_does` fails if the re-simulation is skipped.

**A worker is a spawned process that rebuilds the classifier from the command's arguments.**
Spawned rather than forked, so each worker loads its own models instead of inheriting a parent's ONNX session and thread pool across a fork; the worker reads `EINVOICE_EMBEDDING_THREADS` as `--worker-threads`, and exits when its parent does, so a `kill` of the export leaves no orphan scoring.

**Nothing a delivery file holds may depend on the clock or the process.**
The run id is a digest of the settings, the gzip headers carry a zero timestamp and no name, and session times go to `run-log.jsonl`, which is not delivered.
The code commit is recorded from the first session and kept, so a resume from a later commit warns rather than rewriting it.

**Nor on the machine: a path is recorded relative to the working tree that holds the file, never as the operator typed it.**
The first delivery recorded the inputs as absolute paths, which put the operator's user name into every manifest and codebook sent out.
`recorded_path` asks git for the root of the working tree around each file, so a file in the main checkout's ignored `data/` and a policy in a worktree's `profiles/` both come out repository-relative, and a file outside any working tree keeps only its name, since its checksum already identifies it.
The run id is a digest of the recorded parameters, so it follows: `test_an_export_records_no_path_that_names_the_machine_it_ran_on` runs one export from two checkouts in different places and requires identical files.

**Every row carries taxpayer text, so the output must never be committable.**
The command refuses a destination inside a git working tree unless git ignores it, which in practice means `data/`; the tests use invented lines only, as `release/AGENTS.md` requires of every committed file.
