# Architecture

This page describes how the system is put together and the rules that hold the pieces together.
[`docs/index.md`](index.md) explains what the system is for without code, and each package's `AGENTS.md` carries the detail behind every rule below.

## The cascade

One invoice line goes in and one classified result comes out.
Every line passes through a fixed prelude and then a loop over the configured tiers:

1. **Resolve thresholds.** The line's monetary value selects a value band of the threshold policy, and the band sets how confident each tier must be.
   A line with no value, or one in a currency the policy is not denominated in, takes the policy's `unknown_value_band`.
2. **Normalize.** The description is normalized into the key the cache and the models read.
   The default normalization is `conservative`; `canonical-v1` is a stronger, registered alternative that also repairs garbled characters with the pack's vocabulary.
3. **Numeric short-circuit.** A description that is only digits is ended as unclassifiable.
4. **Intake rules.** The pack's patterns label known template lines, such as bank charges, or end a line out of scope with a reason a reviewer may correct.
5. **Cache admission.** An answer cached for the same normalized description is served only if it was strong enough for this line's band and computed from equivalent context.
6. **Tiers.** Tier 1 is a linear model, tier 2 a semantic index over labelled examples, tier 3 a fine-tuned transformer or, where an authority chooses, an LLM that suggests categories for review.
   Each tier answers only what the tiers before it left, and anything no tier settles waits for human review.

The order is fixed in code, because reordering it silently defeats value-band admission: a cache keyed by description alone would otherwise serve a lenient band's answer to a high-value line.
Adding a tier means adding a `TierSpec`; the loop does not change.

## State and the worker

Lines arrive in the `invoice_landing` table, written by the tax authority's own loader.
A long-running worker ingests them, classifies them in chunks, publishes results, drains tier 3, harvests reviews and runs its retention and housekeeping chores, taking one bounded chunk of each job that has work in turn, so no backlog starves another stage.

State lives behind ports (`ItemStore`, `ReferenceStore`, `AuditLog`, `LockService`, `CommandLog`, `RetentionLog`, `MetricsStore`, `SpendStore`), with a Postgres implementation for production and an in-memory one for tests and batch runs.
Both run the same conformance suite, which is what makes the state layer replaceable rather than claimed to be.

Every command an operator runs is recorded in `command_runs`, and every result records the model, taxonomy, threshold-policy and normalization versions that produced it.

## Artifacts

Each tier's model is a versioned directory selected by path, with a manifest recording the taxonomy it labels into and the fingerprints of the normalization and cleaning it was fitted under.
A process refuses an artifact whose fingerprints no longer match the code that would feed it, so a model is never served text prepared differently from the text it learned from.
There is no registry and no promotion step: a deployment points at the artifact it wants.

Four changes require invalidating the cache: promoting a taxonomy (which does its own), and swapping a tier-1, tier-2 or tier-3 artifact (which the operator must do with `einvoice cache invalidate`).
A change of normalization needs none, because cache entries are keyed by the normalization's behaviour fingerprint and a different normalization never reads them.

## Country packs

Everything specific to one tax authority is data in a pack under `profiles/`: its taxonomy, threshold policy, intake rules, text-repair vocabulary, LLM prompt excerpts, identifier formats screened out of labelled text, and demonstration inputs.
`EINVOICE_COUNTRY_PACK` selects the pack, and the code names no country.
[`profiles/AGENTS.md`](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/profiles/AGENTS.md) says what a pack must and may name, and `profiles/example/` is an invented pack to start from.

## Deployment

Everything runs on CPU in containers: the `einvoice` image for the worker and every command, and a separate dashboard image with read-only database access.
`compose.yaml` runs Postgres and the worker on one host, and the same images run on a managed container platform.
[`docs/runbooks/`](https://github.com/WBG-ITS-Innovation/einvoice-classifier/tree/main/docs/runbooks) holds the operating procedures.

## Left out by decision

Some capabilities were considered and deliberately not built: a local-LLM tier-3 backend, cache warm-up and history backfill jobs (replaying history through ingest fills the cache instead), taxonomy crosswalks, automated taxonomy migration and rollback (a migration is a manual load and promote), self-service tier-2 retraining, threshold-policy simulation, and a dedicated review application (corrections are `review submit` or an `.xlsx` sheet through `review export` and `review import`).
