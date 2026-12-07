# einvoice/llm/ - an LLM as tier 3

The prompt, its parser and spend arithmetic shared with `labeling`, the provider port, and the classifier that puts an LLM behind the `Classifier` port.
The cascade around it is `einvoice/AGENTS.md`'s; the pack key naming the prompt's excerpts and rule is `profiles/AGENTS.md`'s.

| Module | Responsibility |
|---|---|
| `prompt.py`, `spend.py` | The labelling prompt, its answer parser, its excerpt and rule readers, prices, `worst_case` and `reply_tokens`, and `store_budget`, the `budget` the tier takes, built over a `SpendStore` - one copy, which `labeling` imports, so the runtime sends the prompt gold measured |
| `provider.py` | `LlmProvider`, `LlmReply`, `ProviderUnavailable`, `REJECTED`, `ScriptedProvider` - what an LLM backend must answer; `labeling/live.py` drives labelling runs through the same port |
| `tier.py` | `LlmTier3Classifier`, `agreement_confidence` - an LLM behind the `Classifier` port as tier 3 |
| `foundry.py` | `FoundryProvider` - Claude on Microsoft Foundry through the Anthropic SDK's `AnthropicFoundry` client, with its own retry loop |
| `settings.py` | `llm_settings`, `LlmSettings`, `build_llm_provider` - the `EINVOICE_TIER3_LLM_*` settings read and refused by name |

**An LLM answer carries tier 1's confidence when the two agree and 0.0 when they do not.**
One answer per line carries no score of its own, and asking a second time to get one doubles the spend, so the score is agreement with tier 1's best guess, and each band's `tau3` is an operating point read off gold for exactly that score.
The tier reads tier 1's candidates from its context, which `receives_candidates` injects, but `consumes_context_keys` is `()`.
Tier 1's candidates are a function of the normalized description, which is the cache key, and of the tier-1 model, so fingerprinting them adds no distinction and costs every entry: a write fingerprinted the injected key while a read fingerprints the item's own context, which never carries it, so no LLM answer was ever admitted and each write replaced a servable entry for its description.
`test_a_second_carrier_of_a_description_is_served_the_llm_tiers_cached_answer` pins one provider call for two carriers.
What the fingerprint would have caught, a different tier-1 model, is the operator's: with the LLM tier configured, a tier-1 swap needs `einvoice cache invalidate --source-tier tier3` beside the usual `--source-tier tier1`, because every cached LLM answer carries the old tier 1's confidence.

**An abstention is `[Prediction(ABSTAINED, 0.0)]`, and a line left unreadable is `[]`; only the first pre-selects out-of-scope on a review sheet.**
`[]` also follows an unreadable answer after its re-ask, a `max_tokens` cut-off, a refusal and a 400/413/422 rejection, so a sheet reading `[]` as "not a good or a service" put that ruling in front of a reviewer for lines the model never judged.
`ABSTAINED` lives in `taxonomy/schema.py`, which refuses it as a category id, and `einvoice.types` re-exports it.
`run_tiers` never admits it, whatever the band's floor: at a `tau3` of 0 a confidence of 0.0 passes the comparison, so the guard names the category rather than trusting the score.
So it never becomes a `final_category` or a cache entry; `to_row` leaves it out of the output's `tier_predictions`, `confidence_bins` does not count it as a score in either adapter, and `harvest_reviews_once` refuses it even from a taxonomy that slipped it in.
Each of those has its own test, because each reads stored predictions on its own.

**The tier asks the line's raw description, not the normalized text the cascade hands every tier, because that is what gold measured.**
The labelling runs the LLM tier's threshold policy was read from asked each key's representative raw description, stripped, so asking the canonical form would put a different input behind the same operating point.
`receives_candidates` injects `RAW_DESCRIPTION_KEY` beside the candidates, and the tier strips it and falls back to the text it was given when the key is absent or blank; it is not a consumed context key, so it never enters a cache fingerprint.
The raw text can carry identifiers the canonical form drops - names, account or document numbers - and it goes only to the provider the deployment configured.
The cache is still keyed by the normalized form, so a cached LLM answer was given for another raw text sharing that key, exactly as a label attaches to a labelling key rather than to one line; `test_the_llm_tier_is_asked_the_raw_description_and_serves_its_normalized_key_from_cache` pins both halves.

**A line whose answer is unreadable is re-asked alone, once, and the rest of its request keeps their answers.**
An unknown code fails one line; a reply that is not JSON, or one cut off at `max_tokens`, fails every line in it.
A line that fails in a request of its own is not asked again, so one stubborn line costs one extra call, never a loop.
A code written as ASCII digits in quotes (`"57"`) reads as that integer, since the 1M bulk run wrote 5 lines that way and each would otherwise go to review; any other code that is not plainly an integer, a JSON boolean included, is still unreadable.

**Any other exception from the provider or the spend store becomes `ProviderUnavailable` naming its type, chained with `from`.**
An `APIResponseValidationError`, an `AttributeError` reading an unexpected body, a psycopg `OperationalError` from `reserve` or `settle`, a `KeyError` from `settle`: left alone, each escaped the batch call as an ordinary exception, the cascade re-asked every line alone (about 204 calls for a 200-line chunk) and ended each `FAILED`.
Only the type is named, never the message, which may echo the request's lines.
`BaseException`s that are not `Exception`s, an interrupt included, pass through unchanged.
`test_an_unexpected_provider_error_leaves_the_chunk_awaiting_tier3_after_one_call` pins one call, no `FAILED` line and the worst case settled.

**`ProviderUnavailable` is never contained by the tier, and it stops the requests behind it.**
It means the deployment, not the line, is at fault - an outage, throttling past retries, the spend cap - so answering `[]` would have every line decline for a reason none of them has.
The worker thread that sees it sets a stop flag before re-raising, and every later request, a re-ask in flight on another thread included, checks that flag before it reserves spend.
The flag rather than the executor's cancel is what the test pins: cancelling from the caller's thread races the worker that just failed for the next queued request, and usually wins, so a test of the cancel alone passed with the flag removed.
The test waits on the flag itself, by patching the module's `Event`, rather than sleeping until it has probably been set.
A failing request discards, for that pass, the answers its sibling requests were already paid for: the chunk goes back to `AWAITING_TIER3` whole.
Those answers are still remembered (below), so the next pass in the same process does not pay for them twice.

**The tier's `version` is `llm-<provider>-<model>-<sha8>-<effort>-l<lines>`, so every change the run-book calls a swap is a new version.**
The hash covers the system block, so a rule or excerpt edit moves it; the effort and the lines per request change the answers without touching that block, so they are named outright.
The system block is identical for every request, which is what lets a provider cache it; the tier asserts that on every request, as `labeling.live` does.

**`store_budget` reserves a call's worst case against the UTC month of its clock, and refuses with `ProviderUnavailable`.**
A refusal is the deployment's condition, not the line's, so it stops the tier the way an outage does.
Leaving the block without settling, an exception included, releases the reservation; an exception after `settle` keeps the spend, because the call was paid for.
The tier settles at the reserved worst case on any exception once `provider.complete` has been entered, a failing `settle` of the reply's own cost included, because the request may have been billed; a settle that fails again still ends `ProviderUnavailable`, and the block releases.
Worst-case settles can carry a month's settled total past the cap, by at most one worst case per request in flight, and the stderr line below reports it.
A settle that leaves the period's settled total above the cap prints one line to stderr naming the period, the total and the cap: a reservation that went stale while its call was still running was not counted when the others were granted, and nothing else would say the cap was passed.
`spend.py` imports `ProviderUnavailable` inside `store_budget`, because `provider.py` imports `Usage` from `spend.py` and a module-level import would be a cycle.
A test that enters the budget by hand must keep the context manager referenced: one dropped after `__enter__` is collected, which closes the generator and runs its `finally`, so the hold the test meant to abandon is quietly released.

**`FoundryProvider` owns the only retry loop, so the SDK client is built with `max_retries=0`.**
The SDK retries 408, 409, 429, every 5xx and connection errors on its own, twice by default; left on, every attempt the provider counts would be up to three, and `worst_case_seconds` would understate how long a reservation is held.
`worst_case_seconds` is every httpx phase's limit summed - `SETUP_TIMEOUT_SECONDS` (10) each for connect, write and pool, plus `EINVOICE_TIER3_LLM_TIMEOUT_SECONDS` for read - times every attempt, plus `MAX_BACKOFF_SECONDS` for each sleep between them; with the defaults, 150 s, 8 retries and a 30 s back-off cap, that is 26.5 minutes, inside `store_budget`'s 30-minute `stale_after`, and whatever builds the tier must refuse a start where it is not, since a reservation gone stale mid-call lets parallel calls pass the cap.
The client gets an explicit `Timeout` rather than a float, because a float applies the whole figure to each of the four phases separately and the bound would be four times what the setting reads.
It is still not a strict wall clock: httpx's read limit is the longest wait between two bytes, not for the whole body, so a server trickling bytes could hold a request longer; a non-streamed reply arrives in one piece, which is the case the bound is honest for.
A wait honours `retry-after-ms`, then `retry-after` in seconds, as the SDK's own `_parse_retry_after_header` does, and otherwise doubles from `BACKOFF_SECONDS`; either is capped at `MAX_BACKOFF_SECONDS` so a header cannot push the bound out.
An HTTP-date `retry-after` falls back to the doubling rather than being parsed.

**Throttling, a 408, a 5xx (a 529 overload included), a timeout or a lost connection is retried, and still failing after the last attempt is `ProviderUnavailable`.**
An `APIResponseValidationError` is `ProviderUnavailable` at once, counting its attempt as uncertain, since the deployment answered and probably billed it.
A 401, 403 or 404 is the deployment's configuration, which no retry changes, and is `ProviderUnavailable` at once, as is any other status not named here.
The message carries the status, the error type and the request id, never the SDK's message or body, since the tier records it in the audit payload and a body may echo the request's lines.

**A 400, 413 or 422 is a reply with `stop_reason="rejected"`, no text and zero usage, never `ProviderUnavailable`.**
A content filter on one line or one oversized line answers that way, and raising would stop the tier on every pass with the same chunk re-sent, so one line would stall it forever.
The tier isolates a rejected request line by line, as it does an unreadable one, and a line rejected when asked alone ends `[]` for review.
When every line of a multi-line request is rejected alone as well, the tier raises `ProviderUnavailable` naming it a likely configuration fault: no batch of lines all fails on its own content, while a model or parameter the deployment does not take fails every request.

**An attempt that timed out or answered 5xx after it was sent may have been billed, and the tier settles each one at the request's reserved worst case.**
`LlmReply.uncertain_attempts` and `ProviderUnavailable.uncertain_attempts` count them; 429s and connection errors are not counted, since neither reached generation.
The tier settles `prices.cost(usage)` plus that count times the figure it reserved, even when the sum passes the reservation, and `store_budget` reports a settle past the cap; on `ProviderUnavailable` it settles the uncertain attempts alone before re-raising, rather than releasing them as unspent.
It over-counts an attempt the deployment never billed, which is the direction a cap should err.

**A refusal is a reply, never `ProviderUnavailable`.**
The provider returns it with `stop_reason="refusal"`, and the tier isolates the line and ends it `[]` for review; raising would leave a line the model always refuses waiting in `AWAITING_TIER3` forever, re-sent on every pass.

**The system block carries `cache_control: ephemeral`, and `input_tokens` excludes what the cache served or wrote.**
That is the Messages API's usage split, and it is the one `Prices.cost` charges: `cache_read_input_tokens` at the read price and `cache_creation_input_tokens` at the write price, each `0` when the API leaves it out.
`effort` `off` sends `thinking: disabled`; `low`, `medium` and `high` send adaptive thinking with `output_config.effort`, the shape the gold labelling run used.

**`EINVOICE_TIER3_LLM_PRICES` needs all four prices and refuses in its own name.**
`Prices.parse` serves `labeling`'s `--price`, which takes two and derives the cache prices from multipliers; a deployment's price sheet names all four, and a refusal naming a flag the operator never typed would point them at the wrong place.
Only `einvoice.llm.settings` imports `foundry.py`, and only when it builds a provider or reads its `worst_case_seconds`, so a run with no LLM tier never imports the SDK.

**The tier remembers its answers per normalized text, in process, so a repeated description costs one call.**
Under a policy whose every tau3 is 1.0 no LLM answer is `DONE`, the cache stores only `DONE`, and the cascade's rounds put each carrier of a description in its own call, so without the memo every carrier paid.
The memo is an LRU of `DEFAULT_MEMO_SIZE` (100,000) entries keyed by the text the cascade hands the tier, which is the cache key; it holds categories and abstentions, never confidence, which `_prediction` computes from each asking line's own tier-1 candidates.
A line left unreadable is not remembered, so it is asked again.
It is discarded on restart and is not shared between replicas, so after a restart each description is paid for once more; `test_two_carriers_of_a_description_the_cache_cannot_hold_cost_one_call` pins one call across two passes.

**A tier-3 pass refreshes its claims on a timer, so a peer's janitor does not requeue a pass still answering.**
`find_stuck` measures from `processing_started_at`, and nothing else touches it during a pass, so with several replicas a peer's janitor would requeue a chunk whose requests are still in flight after `--tier3-after-seconds`, spending a retry each time until the lines `FAIL`.
`tier3_once(claim_refresh_seconds=...)` runs a thread that calls `ItemStore.refresh_claims` for the batch, one `UPDATE` per interval, until the batch is recorded or released; the worker passes `cli.pipeline._claim_refresh_seconds`, a minute or a quarter of its own `--tier3-after-seconds` when shorter, and `tier3 run` a minute.
Every replica's `--tier3-after-seconds` must exceed that minute, which the default 30 minutes does by far.
The refresh costs one more pooled connection, so both commands' pools grew by one.
`test_a_peers_janitor_does_not_requeue_a_tier3_pass_still_answering` runs the janitor from inside a request with the clock moved 40 minutes.

## Running the tier

**Only `einvoice worker` and `einvoice tier3 run` build the tier, because only they hold the database the monthly cap lives in.**
`classify-batch`, `classify` and `tier3 evaluate` refuse by name when `EINVOICE_TIER3_LLM_PROVIDER` selects it, rather than fall back to the placeholder an operator who set the variable did not ask for; `--no-tier3` still runs tiers 1 and 2.
`EINVOICE_TIER3_LLM_PROVIDER` beside `EINVOICE_TIER3_MODEL` or `--tier3-model` refuses the start, since nothing could say which of the two answered.
`cli.common._llm_plan` makes every start-time refusal before a connection is opened: a setting `llm_settings` refuses, re-worded as `the LLM tier cannot start: <setting> ...`; the pack's prompt; and a `worst_case_seconds` not shorter than `DEFAULT_STALE_AFTER`, naming both numbers and `EINVOICE_TIER3_LLM_TIMEOUT_SECONDS` as the one to lower.
The tier itself is built after connecting, over `PostgresSpendStore`, and the pool grows by `EINVOICE_TIER3_LLM_CONCURRENCY` so each request thread can reserve and settle while the pass holds the taxonomy lock's connection.
`cli.common._llm_provider` and `cli.common._spend_store` are the seams a test replaces with a `ScriptedProvider` and an in-memory store; the same `EINVOICE_TIER3_LLM_EFFORT` reaches the provider's constructor and the tier's keyword, since the provider sends the thinking request and the tier sizes `max_tokens` for it.

**`ProviderUnavailable` is an `einvoice.tiers.TierUnavailable`, and the cascade contains every classifier exception but that one.**
Per-item containment would end every line of an outage `FAILED`, and the batch path's per-item re-ask, which exists to find the one bad row, would multiply the calls by the chunk size against a deployment that is already down or a cap already reached.
So `run_tiers` lets it escape the batch call and the re-ask alike, and it leaves `classify_many` with nothing recorded for the chunk in flight; `test_an_unavailable_tier_escapes_the_cascade_after_one_call` pins one call and no `FAILED` item.
The type lives in `einvoice/tiers.py` so the core never imports `einvoice.llm`.

**`tier3_once` returns what it could not answer with `release_claims`, never `requeue`.**
`requeue` spends a retry, and enough outages would then fail a whole backlog for something none of its items did; `release_claims` moves `TIER3_PROCESSING` back to `AWAITING_TIER3`, refusing any other target before touching the store, with `retry_count` untouched, so the attempt `record_result` derives later is the one tiers 1 and 2 already wrote.
The pass stops claiming, sets `exit_reason="unavailable"` and records the message under `unavailable` in its `tier3_run` audit entry; `tier3 run` prints it to stderr and exits 1.
In the worker, `Tier3RunReport.progressed` is false for an `unavailable` pass whatever it processed first, so the loop falls through to the jobs below and sleeps rather than re-asking a deployment that just failed.
`test_an_unavailable_llm_tier_leaves_the_backlog_and_lets_the_worker_sleep` runs `worker --once` against Postgres with a provider that raises `BaseException` past ten calls, so a spin fails the test rather than hanging it.

**The tier-3 pass seeds each item's stored tier-1 and tier-2 predictions, and records none of them again.**
The pass runs tier 3 alone, so without them `TIER1_CANDIDATES_KEY` is empty and every answer scores 0.0, which only a `tau3` of zero admits.
`tier3_once` reads them with one `ItemStore.tier_predictions` call per claim, scoped to the latest attempt as `get_result` is, and hands them to `classify_many(items, prior=...)`.
`Attempt.seeded` names the tiers that came from `prior`; a result leaves them out of `tier_predictions` unless that tier ran again, so `record_result` writes only what this pass produced.
The stores' `(item, tier, attempt)` key would absorb a re-write today, which is why the test asserts on what reaches `record_result` as well as on the rows: a count of rows passes with the exclusion removed.
The versions come back too, from `ItemStore.tier_model_versions`, and `classify_many(prior_versions=...)` seeds `Attempt.model_versions` with them.
`record_result` writes every tier's version column from the result, so a pass seeding predictions alone wrote NULL over tier 1's version and erased the provenance of the very confidence the LLM's answer carries; the cache entry names it too.
`test_a_tier3_pass_keeps_the_versions_of_the_tiers_before_it` pins it for both adapters.

**`MetricsStore.llm_spend` returns None for a month with no `llm_spend` row, and never a cap.** None is how a deployment that never ran the LLM tier reads, and `einvoice report` and the dashboard both omit the spend section then rather than print a zero.
The cap is configuration, so the store returns `cap_usd` unset and the caller fills it from `EINVOICE_TIER3_LLM_MONTHLY_CAP_USD` through `monthly_cap_from`, which lives in `spend.py` rather than `settings.py` because the dashboard image imports it and `settings.py` reaches the provider SDK.
Reserved counts only live reservations, by the same `DEFAULT_STALE_AFTER` the spender uses, so a crashed worker's hold stops shrinking the displayed headroom as it stops shrinking the real one.
