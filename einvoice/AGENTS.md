# einvoice/ - the runtime that processes items

The cascade, its tiers, the worker loop and the fixtures that exercise them.
The state ports live one directory down in `einvoice/adapters/AGENTS.md`, and the tier artifacts each have a run-book: `docs/runbooks/tier1-model-bundle.md`, `tier2-semantic-index.md`, `tier3-model.md`.
Repository-wide conventions and the command surface are in the root `AGENTS.md`.

## `einvoice/` - the runtime that actually processes items

The cascade: one item in, one classified result out. This is the *runtime*, distinct from `training/` and `preprocessor/` (text steps).

| Module | Responsibility |
|---|---|
| **`ports/`** | **Every port protocol, one module per concern, with the contract each implementation must satisfy.** Imports no implementation - a test enforces that |
| `types.py` | `Item`, `Prediction`, `ClassificationResult`, `ItemState` |
| `normalize.py` | Cache-key normalization (configurable) and `is_numeric_only`. `canonical-v1` wraps `preprocessor.canonical.canonical` and is registered but not the default; its extra `probes` join its fingerprint only, so `conservative` and `aggressive` keep the digests shipped artifacts are pinned to |
| `context.py` | `fingerprint(context, keys)` - the second admission condition |
| `intake.py` | The pack's intake patterns, before the cache: a category ends an item `DONE`, a reason `OUT_OF_SCOPE` |
| `tiers.py` | `TierSpec`, `run_tiers`, `default_tiers` |
| `cascade.py` | `ClassifyContext`, `Attempt`, `CacheMode`, `CacheLayer`, `ItemClassifier`, `build_item_classifier` |
| `classifiers.py` | `StubClassifier`, `ScriptedClassifier` (adapters) |
| `bundles.py` | The tier-1 model bundle format: `BundleManifest`, `Bundle`, `read_bundle` - stdlib-only, since this is what the runtime reads |
| `tier1.py` | `Tier1BundleClassifier`, `load_tier1` - the trained tier-1 model behind the `Classifier` port |
| `tier2.py` | `Tier2IndexClassifier`, `load_tier2`, `ENCODE_BATCH` - the tier-2 semantic index behind the `Classifier` port |
| `indexes.py` | The tier-2 index bundle format: `IndexManifest`, `Index`, `read_index`, `DEFAULT_TOP_N`, and every refusal a load makes |
| `embeddings.py` | The embedding-model artifact format (`EmbeddingManifest`, `EmbeddingModel`, `read_embedding_model`), the ONNX encoder `OnnxTextEncoder`, and `PassageProbes` |
| `tier3_models.py` | The tier-3 model artifact format: `Tier3Manifest`, `Tier3Model`, `read_tier3_model`, `Tier3ModelError`, `OnnxSequenceClassifier`, and every refusal a load makes. Mirrors `indexes.py` beside `embeddings.py` |
| `tier3.py` | `Tier3Classifier`, `load_tier3`, `CLASSIFY_BATCH` - the fine-tuned tier-3 model behind the `Classifier` port |
| `corpus.py` | `LabeledExample`, `read_labeled_corpus` - a labeled file becomes examples with their labels resolved to category ids. `prepare_examples` and `cap_per_category` are selection, not reading: the first drops what tier-1 training also drops (a conflicting label, too little text, a duplicate), the second caps what survives per category. Holding examples back is `splits.py`'s |
| `splits.py` | `split_by_content`, `split_by_group` - hold back by exact text, or by a corpus's near-duplicate group |
| `tier2_build.py` | `build_index` - the index format's only writer. Imports scikit-learn, for the isotonic calibrator it fits into a manifest |
| `tier3_build.py` | `build_tier3_model` - the tier-3 format's only writer. Fits the calibrator, records the parity fixture, derives the version, the same shape as `tier2_build.py` one tier over |
| `tier_evaluate.py` | `evaluate_classifier`, `evaluate_index`, `compare_cascade`, `compare_tiers`, `ClassifierReport`, `CascadeReport`, `StagedReport` - what `einvoice tier2 evaluate` and `einvoice tier3 evaluate` both report. `compare_tiers` is a cascade of any length, each stage measured on what the earlier ones left, which is what makes a three-stage tier-1/2/3 comparison and the older two-stage `compare_cascade` shape agree about what "escalated" means rather than risk two definitions. Imports scikit-learn, for macro F1 |
| `evaluation.py` | `precision_coverage_curve`, `coverage_at`, `reliability_bins`, `brier_score`, `expected_calibration_error` - the one definition of each metric both sides need |
| `cache.py` | `CachedResult`, `InMemoryCache` (adapter) |
| `sources.py` / `sinks.py` | File `DataSource` / `OutputSink` adapters |
| `jobs/` | Thin drivers over the state ports, kept out of `cli/` so `worker.py` drives them too: `classify` (and ingest), `tier3`, `janitor`, `output` (and harvest), `review_sheets`, `reference` (promotions, invalidation, locks), `purge`, `reapply`. Patch the module that reads a name |
| `worker.py` | `Worker`, `Job`, `Chore`, `every`, `daily_at`, `WAIT_SLICE_SECONDS` - the work-conserving round-robin loop over the jobs above, woken by a `Waker` and, for its clock-driven chores, gated by a `LockService` |
| `bootstrap.py` | `ensure_reference_data`, `ReferenceBootstrap` - promotes the taxonomy and threshold policy the worker ships with, only on a first start where nothing is already current |
| `metrics.py` | The shapes a `MetricsStore` answers with, plus `TIER_ORDER`, `CACHE_RUN_KINDS` and `check_since` - the things both adapters must agree on exactly. Plain data: no I/O, no SQL, no adapter imports |
| `drift.py` | The three drift signals over `MetricsStore`, one evaluation for the dashboard and `einvoice report` |
| `retention.py` | `RetentionPolicy`, `resolve_retention`, `validate_retention`, `TARGETS`, `INDEFINITE` - what the pipeline keeps and for how long, as plain data with no I/O |
| `config.py` | The environment-variable schema, resolution and redaction - one source for `config show` and for what an audit record may carry |
| `command_audit.py` | `audited_call`, `start_quietly`, `finish_quietly` - opens and closes one `command_runs` row around one unit of work, shared by `cli.run_audited` and the worker so the two cannot drift on what a row carries or how a failure is recorded |
| `cli/` | Every command: `parser` (one module per command group, composed by `build_parser`), `common` (connect, tiers, LLM plan), `audit` (`run_audited`), `commands` (`HANDLERS`, `main`), handlers in `batch`, `pipeline`, `reference`, `models`, `review`, `ops`. Patch the module that reads a name, not the package, which re-exports no seam |
| `setup/` | `run_setup`: asks each `.env` setting, checks it as the worker would (`checks`), writes the file; host only, never in the image |
| `adapters/postgres/` | The Postgres implementation of every state port - see below |

**`config.redact` parses a DSN with `urlsplit` rather than pattern-matching it.** A password may contain `@` or `:` and a username may be an email address, so the password's boundaries are not findable by scanning the string - a regex anchored after `://` leaves the tail of an `@`-containing password in plaintext, and fails to match at all on an email-style username, printing the whole password. A secret that does not parse as a URL is hidden whole, since it has no separable non-secret part.

**`redact` fails closed.** "No password found" and "password could not be located" are different states, and only the first is safe to show - `urlsplit` ends the authority at the first `/`, `?` or `#`, so a password containing one of those reports no password at all. When userinfo-shaped text appears beyond the authority, the value is hidden whole. It over-redacts a passwordless DSN with an `@` in its database name, and that is the correct direction to err.

**`config.scrub_secret` covers free-form text a DSN's password can leak into**, which `redact` does not: a connection failure can echo the DSN it was trying inside an exception message. It replaces only DSN-shaped occurrences - the whole connection string, a URL's `:password@` userinfo, a `password=` keyword field - never the bare password by itself: a deployment whose password collides with an ordinary word, its own project name for instance, would otherwise see that word blanked out of every unrelated message it appears in.

`cli.run_audited` scrubs an exception's message before recording it as a command run's `error_message`, and before re-raising it on the `SystemExit` path, where that message is what the CLI itself prints. On the generic exception path the original exception is re-raised unscrubbed, so an uncaught connection error still prints its raw message via Python's own traceback - rewriting an arbitrary exception to scrub it would destroy its type and traceback, which costs more in debuggability than it buys. This is accepted rather than fixed: the readership `scrub_secret` guards against is the audit table's, which is wider than the credential's holders, not a container's stderr - an operator who can read a container's journal already holds the environment file that DSN came from.

**Do not "fix" `FileOutputSink` into appending.** The spec once described it as appending and it rewrites, which reads like a bug to correct. It is not: rewriting the complete set is what keeps a retry from duplicating rows, so appending would break the idempotency `OutputSink` requires. The sink declares `supports_partial_results() -> False` to say so, and `ports/io.py` carries what each answer obliges - which is the copy to change if any of this needs restating.

**`FileOutputSink.write` never writes the target in place.** It writes to a temporary file in the target's own directory and `os.replace`s it over the target, because a write in place truncates the file before the new rows exist, and a consumer reading during that window sees a partial file it cannot tell apart from a complete one. The temporary file is a sibling of the target because `os.replace` is atomic only within one filesystem; across filesystems the rename fails outright with `EXDEV` rather than degrading into a copy. `OutputSink.write` returns a `WriteReceipt` rather than a bare count for the same reason `parts` exists on it: a fan-out sink needs somewhere to report a per-part breakdown, and retrofitting that onto an `int` later would be a second return shape.

**The output file's `tier_predictions` column records what each tier answered whether or not its band admitted the answer, and blank is not `{}`.**
An item the thresholds turned away carries no `final_category` and no `final_confidence` - nothing was accepted, so those columns are empty by construction - which left the score it was turned away on recorded nowhere, even though `ClassificationResult` has carried the field all along for exactly this purpose.
The rows a threshold refused are the rows a threshold change has to be evaluated on, so a coverage-at-tau question could not be answered from the file the run produced.
`to_row` names the two fields it serializes rather than reading them off `Prediction`, so widening that dataclass does not silently widen a published format.
The blank-versus-empty-object distinction is load-bearing: `ItemStore.unexported` returns results whose `tier_predictions` is deliberately unpopulated, to avoid a per-item query, and `{}` written for that case would read as "no tier answered" rather than "what the tiers answered was not loaded".
`FileOutputSink` only ever sees cascade-built results today, since `einvoice output` refuses it, but the column is written by `to_row`, which `InMemoryOutputSink` shares.

**`MultiSink` does not extend true atomicity across its children, only idempotency.** A child raising after an earlier child already wrote leaves that earlier write visible - there is no rollback across sinks, only a propagated exception, so the caller marks nothing exported and the next run re-delivers to every child including the ones that already took it. That is sound rather than lossy only because every sink `write` is given must tolerate re-delivery as a no-op; describing `MultiSink` as providing the same all-or-nothing guarantee its leaf sinks do overstates it, which is the mistake to avoid when documenting a fan-out.

**The worker's output job drains through `ExportDrain`, which keeps the keyset cursor between chunks and drops it when a batch offers fewer than `limit` items.** A cursored read cannot see an item that became owed behind the cursor, so a drain ends only on a cursorless empty read. `einvoice output` runs one batch, cursorless.

**`einvoice output`'s `--sink` accepts only `postgres`, and that is not an oversight to complete.** `export_once` writes in batches and refuses any sink whose `supports_partial_results()` is False before writing anything - `FileOutputSink` answers False for the reason given under "Do not 'fix' `FileOutputSink` into appending" above, and `MultiSink` answers `all(child.supports_partial_results())`. `FileOutputSink` and `MultiSink` stay built (`FileOutputSink` serves `classify-batch`, one call per run) - so wiring either into `output` needs the job's batching to change first.

**Interfaces live in `ports/`; implementations do not.** Each port method documents what an implementation must guarantee, what it may assume the caller already did, and what it must not do - which is what someone writing a second implementation needs. Adding a port means adding it there, with that contract, and asserting the adapter satisfies it in `test_ports.py`.

**The cascade is a fixed prelude followed by `run_tiers`, an explicit loop over the configured tiers.** Build once per job:

```python
clf = build_item_classifier(
    cache=cache, policy=policy, taxonomy_version="v1", tiers=default_tiers(t1, t2, t3)
)
results = list(clf.classify_many(items))
```

- **Bind per job, not per item.** Everything except thresholds is a per-run concern - model versions, policy version, taxonomy, normalization - so a batch gets a consistent view and the next run picks up what has since been promoted. Injecting a provider-backed `resolve_thresholds` makes resolution per-item, trading that consistency for freshness; a deliberate choice, never the default.
- **The prelude order is fixed in code on purpose:** resolve thresholds, normalize, numeric short-circuit, intake rules, cache admission, tiers. Thresholds must resolve before cache admission, and normalization must precede both the numeric test and the cache key. A configurable order would let someone silently defeat admission or key the cache on raw text.
- **Adding a tier means adding a `TierSpec`; the loop does not change.** A parametrized test in `test_tiers.py` covers a fourth tier to hold that. What used to be an `extra_stage` - a taxonomy validator, per-item tracing, a tier-3 budget guard - now goes in the job loop around `classify`, or in `run_tiers` itself, deliberately: the design keeps cascade routing outside the configurable surface.
- **`TierSpec.threshold` is a name (`"tau2"`), not a lambda**, so the spec is data; an unknown name raises.
- **The cache entry is built once, in `CacheLayer.entry`, on whatever `run_tiers` returns.** A newly added tier is covered without touching it; a parametrized test in `test_tiers.py` asserts that for every tier, including a fourth.
- **`CacheLayer` carries the normalization's behaviour fingerprint and passes it on every lookup and put**, computed once per job by `build_item_classifier`, so an entry is read only under the normalization that wrote it.
- **Reads and writes both live in `CacheLayer`, with `CacheMode` governing the two independently.** Turning the cache off is a mode, never a stub adapter: the `Cache` contract in `ports/cache.py` requires `put` to store an entry and `lookup` to return whatever is stored, so an adapter that discarded writes would be lying about what it is.
- **`Attempt` is the only place results are constructed.** It previously happened six times inline, which is why every change touched one file. Keep it that way; `test_the_cascade_builds_no_results_inline` asserts it over every method that carries the cascade and over the tier loop. `_failure` is the single exception and is deliberately a module function: it exists for a prelude that died before a context existed, which is the one case with no `Attempt` to build a result from.
- **`classify_many` is the implementation and `classify` calls it with a list of one.** Two implementations is how the single-item path and the batched one come to disagree about something nobody is looking at, and the single-item path is the one nearly every test uses; a test pins that `classify` stays a delegation. Each tier is then asked once per chunk, about only the items the tiers before it left - which is the whole speed argument, since a sparse matrix multiply, an ONNX session or a remote request costs about the same for five hundred rows as for one. Measured on the 220,288-row corpus against the tier-1 bundle: 274 rows/s one item per call, 35,567 at a chunk of 512.
- **Items are ordered into rounds inside a chunk, and that is what keeps batching from changing an answer.** An entry is keyed by the normalized description alone, so the only entry an item can read is one another carrier of its own description wrote. The k-th carrier goes in round k: every description inside a round is then distinct, so nothing in a round touches an entry anything else in that round touches, and rounds run in order, so every earlier carrier has read and written before a later one is asked. Scored as one flat batch instead, three rows reading `aceite de oliva` at 100, 800000 and 100 answer `alimentos`, `joyeria`, `alimentos` where one at a time they answer `alimentos`, `joyeria`, `joyeria`: the third inherits the entry the second upgraded.
  Distinct descriptions also make a round's one `lookup_many` and one `put_many` equal to each item's own calls; one read per chunk gives the flat batch's answer.
- **`chunk_size` is a performance knob and has to stay one.** `test_a_chunk_answers_every_item_the_way_one_at_a_time_does` runs a corpus at several sizes against a chunk of one and compares the results, what the cache ends up holding, and what the run reports about its own cache. It is parametrized rather than run at one size because a chunk of 2 passes it even with rounds removed, the repeats falling either side of the boundary.
- **One bad row still fails alone, which a batched call does not give you for free.** A raise from a batch call names no item, so the batch is re-asked one item at a time to find out whose it was. An answer of the wrong length is refused on the same terms rather than zipped: zipping one that skipped an item gives the skipped item the prediction belonging to the item after it and leaves the last item of the batch with no result at all. `supports_batching` gets a reader for the first time here - a tier answering False is asked per item from the start, since its `classify_batch` is a loop over `classify` and a raise part way through discards the answers already computed.
  A raising `lookup_many` or `put_many` is re-asked one description at a time, so a refused one fails only its item; `StoreUnavailable` raises at once.
- **Deliberately not injectable:** the admission rule and `is_numeric_only`. Admission is what the entire value-band feature rests on, and making it swappable invites exactly the bug it prevents. What legitimately varies is the thresholds, already injected.

## The worker loop

**The loop is work-conserving and rotates.**
A pass runs a due chore first; else one bounded chunk of the first job with work from `Worker._next` through the table (ingest, classify, output, tier 3, review harvest), then sets `_next` past it.
A job without work, or without progress, is skipped and `_next` stays; a pass finding none returns and the loop sleeps.
A job that raises keeps `_next` on it, because skipping past it would let other jobs' successes reset the failure count and a broken job never stop the worker.
A fixed priority table once kept tier 3 waiting until output drained; rotation bounds each job's wait to one chunk of each other job (`EINVOICE_WORKER_TIER3_CHUNK` shortens it).

**A job that has work has not necessarily made progress, and the loop must tell the two apart or it never sleeps.**
`Job` carries a `progress` predicate over the chunk's report alongside `has_work`; a chunk reporting none falls through to the next job instead of ending the pass.
One queue has a permanent state where the two disagree, by design: `harvest_reviews_once` leaves a review whose category no active taxonomy recognizes pending - never recorded, never marked - so that correcting the row by hand is enough to have it taken, which keeps `has_pending_reviews` true for that row for as long as it stands.
Read as progress, that one row means the loop never reaches its waker: measured against a live database with `einvoice worker --once`, it wrote 13,154 `review harvest` rows into `command_runs` and as many into `audit_entries` in sixty seconds, at 100% CPU, under `restart: unless-stopped`, against a 365-day retention on that table.
Two hand-reachable routes get there - a SQL correction the design blesses, and a promotion that drops a category while a review awaits harvest - and the transient two-worker ingest case is the same defect: a peer's uncommitted claim leaves `has_unconsumed` true while the claim itself returns nothing.
Falling through rather than returning is the other half: a stuck job must not starve the rest.
Each `progress` reads the count that shrinks that job's own queue rather than the count it was offered - `claimed` for ingest, `processed` for classify, `progressed` for tier 3, `marked` for output, `recorded` for harvest.
A job that runs still audits its pass, including one that found nothing; what changed is only whether that pass counts as a reason not to sleep.

**A counter that lives on an object the worker builds once is a running total, and a job that records it per run turns that into a quadratic one.**
`CacheCounters` lives on the `CacheLayer`, which lives on the classifier, and `worker_command` builds one classifier for tiers 1 and 2 and one for tier 3 and runs every chunk of a backlog through them. `classify_once` and `tier3_once` each write one `cache` payload per run and `PostgresMetricsStore` sums those payloads across runs, so recording the raw counts sums a running total: measured on the 220,308-row corpus, 223 classify chunks reported 13,133,791 lookups and 943 tier-3 chunks reported 88,642,018, against at most one lookup per item.
Both jobs now snapshot the counters before their loop and record `since(baseline)`: with one command per process the running total and the run's own figure were the same number, so a job reading state off a long-lived object has to say which window it means.

**Nothing interrupts a waiting `Waker`, so `Worker.run` takes its idle sleep in slices and re-reads the stop flag between them.**
`WAIT_SLICE_SECONDS` bounds how long a `SIGTERM` waits behind an idle worker; the poll interval does not, and at its 300-second default it outlasts `stop_grace_period: 120s`, so an unsliced wait made every ordinary stop of an idle worker a `SIGKILL` at exit 137 with the worker's own `command_runs` row left open - which the run-books teach an operator to read as a container that was killed.
A wake still ends the whole wait, so slicing costs latency only when nothing arrives.
`Waker`'s own contract carries the clause that makes this work: a shorter timeout must return sooner, which `test_the_timeout_is_an_upper_bound_a_caller_can_shorten` pins by making five short waits in a row.

**The heartbeat's age must bound a chunk, not the poll interval, and three touch sites are what make that true.**
The loop touches it once per pass, again between the slices of every idle wait, and `tier3_once` touches it once per cascade chunk it finishes.
The cascade yields a chunk of `ItemClassifier.chunk_size` results together, so the window has to exceed one cascade chunk of tier-3 work.
`tier3_once` claims `batch_size` rows at a time, so `EINVOICE_WORKER_TIER3_CHUNK` bounds the chunk as well as the claim.
Without the in-wait touches the healthcheck window would have to exceed `EINVOICE_WORKER_POLL_SECONDS` and raising that interval would silently break the check; without the per-chunk touch a claim of several cascade chunks at LLM speeds would outlast any window worth setting, and on the Kubernetes path the run-book recommends a liveness probe would kill the worker every time it started one.
Per cascade chunk rather than per claim, because the worker passes `batch_size=limit` and takes everything in one claim, which leaves a per-claim call firing once.
So `compose.yaml`'s ten-minute window has to exceed the longest run of work that touches none of the three: one ingest, classify or harvest chunk (`--limit`) or output one (`--output-chunk`).
The loop's own touch is inside its `try`, so an unwritable path is counted against `MAX_CONSECUTIVE_FAILURES` and announced rather than taking the process down with a raw traceback into a restart loop; the in-wait touch swallows its own failure, since the call at the top of the next iteration reports the same condition inside that guard.

**`classify_once` and `tier3_once` record each cascade chunk with one atomic `record_results`.**
Item by item cost two commits per item.
A FAILED result is recorded like any other. If the batch raises, `jobs/_record.py` rewrites it row by row, counts rows written, leaves a failing row claimed for the janitor and re-raises its first error; `StoreUnavailable` re-raises at once, as each row would wait out a pool timeout.
On `TierUnavailable` recorded chunks stay and the rest are released.

**A chore re-reads `last_finished` under its own lock, and a lock already held by a peer counts as this interval's run.**
Both exist so two replicas never run a chore back to back: a worker that read "not due yet" while a peer already held the lock must not treat the chore as still owed once that peer finishes it, and a worker that loses the race for the lock must count the peer's run as its own rather than retrying every idle iteration.
`test_a_chore_re_reads_the_log_under_the_lock` and `test_a_chore_held_by_a_peer_is_skipped_for_the_interval` in `einvoice/tests/test_worker.py` pin the two halves of this.

**That read is filtered to the worker's own trigger, because `purge` is also a command an operator runs by hand.**
`last_finished` filters on command and a zero exit status, and `command_name` produces the same `purge` string for both - so an unfiltered read let a manual run, including a `--dry-run` that deleted nothing and a `--target X` that touched one table, cancel that day's real retention pass, and a worker restarted afterwards skip the day entirely. `CommandLog.last_finished` takes an optional `trigger` for this; `einvoice report`'s unfiltered reading of the same rows is unaffected.

**The `metrics fold` and `backlog snapshot` chores are `Chore(audited=False)`: no `command_runs` row, and due by the process's own last run.**
Once a minute, a row per run is 525,000 a year against that table's 365-day retention.
With no row to read, two replicas may both run one in a minute: the fold serializes on its advisory lock and a second snapshot is harmless.
A failure still reaches the loop's warning and failure count.

**A tripped purge integrity alarm disables the chore through its `due` rule, never by leaving the body to keep raising.**
`Worker._due_chore` stamps a chore's `last_finished` only after a run that returns without raising, so a chore whose body keeps raising is retried a poll interval later, not on the next pass ahead of the jobs - and each such attempt costs one of the loop's `MAX_CONSECUTIVE_FAILURES`, enough of which in a row exit the worker and hand it to the restart policy, which then restarts it to retry the identical broken purge.
`_due_unless_tripped` wraps the chore's `due` rule instead: once `_guarded_purge` has recorded a tripped alarm, the wrapped rule reports `False` forever in that process, so the chore is never scheduled again and never touches the failure count at all.

**Coalescing a burst needs a drain window, because a drain with no window collects only what has already crossed the wire.** `PostgresWaker.wait` returns on the first notification and then drains whatever queued behind it; draining with `timeout=0` leaves the rest of a burst still in flight to wake the very next wait. The contract permits that as a spurious wake, but it made `test_wakes_coalesce_into_one` fail once in twenty-five runs. `COALESCE_WINDOW_SECONDS` (0.05) is the drain window: none in fifty with it, at that much latency per wake.

**`Waker.wait` must never raise, and that clause is verified per adapter rather than by the shared `WakerContract`.**
A lost `LISTEN` connection is reported as an ordinary timeout, because the loop reads state through the `has_*` checks rather than trusting the wake event, so a missed or coalesced notification costs at most one fallback poll and never a stuck row.
Inducing a transport failure is adapter-specific, so `WakerContract` exercises only what every `Waker` shares - a wake before a wait, two wakes coalescing to one, an honest timeout with no wake - and leaves the never-raise clause to `test_a_lost_listen_connection_is_reconnected` in `einvoice/tests/test_postgres_worker.py`, the same way an `AuditLog` entry's shape is pinned by no conformance test, which `einvoice/adapters/AGENTS.md` records.
The notification is a latency optimization, never the source of truth: the `has_*` reads decide whether there is work, on every iteration, wake or no wake.
Which means only a landed batch is prompt. A `review submit` or a hand correction fires no `NOTIFY`, so the worker finds it through `has_unexported` or `has_pending_reviews` on its next idle poll (236 seconds later, measured at the 300-second default). That is the design working, and it is why `EINVOICE_WORKER_POLL_SECONDS` still matters on a deployment where `invoice_landing` is the only thing anyone expects to arrive.

**`worker` is in `UNAUDITED_COMMANDS`, and the reason is a bootstrapping order rather than a policy exemption.**
On a first start against an empty database, `command_runs` does not exist until the worker has run its own migration, so the ordinary pre-connection audit wrapping every other command would have nowhere to write before that point.
The worker instead opens its own row after migrating, through the same `audited_call` path `run_audited` uses for everything else, so a `worker` row reads exactly like any other command's once it exists - the exemption is only from the pre-connection wrapping, not from being audited at all.

**`Worker.run` catches `Exception`, not `BaseException`, and that is a sharp edge rather than a settled contract.**
A job that raises `SystemExit` escapes the loop entirely and ends the whole worker process instead of being logged and retried, because `SystemExit` is a `BaseException`.
`harvest_chunk` raises `SystemExit` today for a condition that is unreachable in practice - the bootstrap above always leaves a taxonomy current - so this has not yet been observed running, but it is recorded here as an open question rather than resolved: either `Worker.run` should widen its catch to `BaseException`, or no job may ever raise `SystemExit`, and this branch takes neither position.

**`worker_command` restores the signal handlers it installs, in a `finally` around the whole connection attempt.**
`_stop_on_signal` replaces the process's `SIGTERM`/`SIGINT` handlers with one that sets the loop's stop flag, and a signal handler is process-wide state rather than something scoped to one call - left in place, a later `KeyboardInterrupt` in the same process, an in-process test suite included, would set that stop flag instead of raising.
This is the same discipline as the existing rule about a pooled connection's `SET ROLE` leaking into whichever test borrows it next: state installed for one call must be undone in a `finally`, not left for the next caller to inherit.

**A validating `type=` reaches a flag's default only when that default is still a string, so an `_env_default` must never be pre-converted.**
argparse applies `type` to a default lazily, inside `parse_args`, and only when the value it finds is a `str`; a default already converted at parser-build time - `float(_env_default("EINVOICE_WORKER_POLL_SECONDS"))` - is handed through untouched. The guard then fires on a typed flag and on nothing else, which is the wrong half: `.env` is the route an operator edits, and a flag is the route a test happens to take. Measured with the four worker flags pre-converting, `EINVOICE_WORKER_JANITOR_EVERY=0` resolved to `-5.0`/`0.0`/`0` with no refusal at all - and `every(0)` is due on every pass while a chore, unlike a job, has no progress predicate to fall back on, so that one variable reproduces the audit flood the progress rule removed. Pass the raw string (`default=_env_default(...)`) and let `type` do both jobs; `config.get` returns `'300'` as a `str`, so an unset variable still resolves to the schema default. `test_every_positivity_guard_on_the_worker_reaches_its_default` asserts this structurally over the parser's own actions, because a test that only tries values covers the flags someone remembered to list.

**`config._json_safe` converts a `datetime` but not a `datetime.time`, so `--purge-at` keeps its raw `HH:MM` string on `args` rather than a parsed `time`.**
Every CLI argument reaches the audit row through `_json_safe`, and a `time` value would raise there on every invocation since JSON has no representation for one.
`worker_command` parses `args.purge_at` into a `time` itself, inside the handler, after the argument has already been captured for the audit row.

**`daily_at` resolves against the container's own local midnight, and `EINVOICE_WORKER_PURGE_AT` is read in that same zone.**
A purge slot of `03:30` means 03:30 in whatever timezone the container's clock is set to, not UTC unless the container is UTC, so a deployment that wants the slot to land at a particular wall-clock hour has to set the container's timezone rather than the variable.

**A model line in `.env` naming a directory whose weights are missing refuses the worker's start; an unset line runs the placeholder classifier for that tier.**
This is deliberately asymmetric: a variable an operator set states an intent that the artifact be there, so a missing file under that path is a configuration error worth failing loudly over, while a variable nobody set is read as "no model chosen yet" and falls back exactly as `StubClassifier` always has.
`.env.example` therefore ships all four model lines commented out rather than assigned: `models/` commits each artifact's manifest and gitignores its weights, so a fresh clone that copied an assigning template would have `docker compose up -d` refuse the start and the restart policy repeat that forever - which is exactly the one-command launch the worker exists to make true.

**No run-book seeds the `einvoice_models` volume: `./models` is a read-only bind mount, already at `/models` in every container.**
`test_no_runbook_mentions_the_retired_path` keeps `deploy/onprem`, `/etc/einvoice/env` and `einvoice_models:/models` out of every run-book.

**The models are stubs, deliberately.** `StubClassifier` satisfies the `Classifier` interface so the whole system can be built and exercised before any model is trained. It is not a fallback or a degraded mode. Two properties matter:

- **Determinism comes from `hashlib`, never `hash()`.** Python randomizes `hash()` of `str` per process, so a `hash()`-based stub answers differently every run - which presents as erratic cache behaviour rather than as the bug it is. A test spawns two interpreters and asserts they agree, and a CLI test asserts byte-identical output across runs.
- **`confidence_range` steers the cascade.** `(0.0, 0.5)` forces every item past a tier; `(0.9, 1.0)` makes it accept everything. That is how each branch gets exercised and how escalation rates can be observed pre-training.

Four more things to know before changing the cascade, beyond its prelude order:

- **Cache admission has two conditions, not one.** Strong enough for this item's thresholds, *and* computed from equivalent context. `test_cascade.py` has a round trip for each; the value-band one encodes the design's defeat scenario verbatim. If either fails, the feature is broken even when everything else passes.
- **Cache entries are self-describing.** They record the context *key names* their fingerprint covers, so a reader can recompute an asking item's fingerprint without knowing the producing classifier's current configuration - which may have changed. Key names only; no context values, so no taxpayer data enters the cache beyond the description already keying it.
- **`tier3=None` means `AWAITING_TIER3`, not `LOW_CONFIDENCE`.** That models production, where the worker's `classify` chunk passes `None` for tier 3 and a separate `tier3 run` job in the same loop drains `AWAITING_TIER3` whenever a tier-3 model is configured. Running tier 3 inline is a property of the batch runner, `classify-batch`, alone.
- **Tier 3 receives the earlier tiers' candidates** under the reserved context keys in `tiers.py`, injected into a *copy* so the item's context is never mutated. The default tier-3 strategy is the full taxonomy and ignores them; a candidate-constrained implementation reads them, with no interface change.

Low-confidence and failed items are never cached. A classifier exception is contained per item as `FAILED` with the error recorded, so one bad item cannot kill a batch; `TierUnavailable` escapes, see `einvoice/llm/AGENTS.md`.
**`review submit` validates category membership itself, because `ItemStore.record_review` cannot.** The store has no taxonomy to check against, so the command reads `ReferenceStore.current_taxonomy()` and checks the category against `Taxonomy.by_id()` before calling `record_review` - the only place in the codebase category membership is validated. A malformed review does not stay one wrong row: `review harvest` copies it into `reviewed_examples`, and a bad category there is a poisoned training example that outlives the item, which is why that job re-validates on its own. Refusals, in order: not exactly one of `--category` and `--out-of-scope`, a reason outside the gold set's two, a defaulted `EINVOICE_ACTOR`, for a category no active taxonomy (validating against nothing would wave every category through) or a category outside it, and an item `record_review` reports as not awaiting review - that last check is `record_review`'s own state guard, read as a refusal rather than re-checked here first, so there is no check-then-write race between the command and the store.

**The actor check tests provenance, not the value.** `EINVOICE_ACTOR` defaults to `"unknown"` so a scheduled job's audit row is never actor-less - a plain `if not actor` on `config.get("EINVOICE_ACTOR")` can never fire, since `get` always returns that default when the variable is unset, and the check would be dead code. A defaulted value is fine for a scheduler but not for a human decision overriding a classification, so the command instead calls `config.source_of("EINVOICE_ACTOR")` and refuses when it reports `"default"` rather than `"environment"`. `source_of` delegates to `resolve` so the two functions can never disagree about a setting's provenance, and it is deliberately not a check against the literal `"unknown"`, which would refuse an operator legitimately named so who set the variable explicitly.

The order matters for testing as much as for behaviour: a test of the taxonomy refusal that forgets to set `EINVOICE_ACTOR` trips the actor refusal instead, and a test of the actor refusal must unset the variable *after* the fixture that sets it, not merely omit setting it itself. Every refusal test in `TestReviewCommand` pins its expected message with `match=` rather than asserting only that some `SystemExit` was raised, for exactly this reason.
