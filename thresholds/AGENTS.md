# thresholds/ - how much confidence is enough

Value bands, admission, and the two promotion rules that point in opposite directions.

## Threshold policy: how much confidence is "enough"

`thresholds/` implements the design's value-band policy. The confidence a classification must reach is **not a global constant** - it is resolved per item from that item's monetary value, so a trivial line clears on a weaker signal than a consequential one.

- `thresholds/schema.py` - `Band`, `ThresholdPolicy`, `Thresholds` types, YAML loading, and `validate_policy`.
- `thresholds/routing.py` - `resolve_thresholds(policy, line_value, currency)` and `admission_reason(source_tier, confidence, thresholds)`, of which `admit` is the yes/no reading.
- `<pack>/thresholds/v1.yaml` - a pack's starting policy; `profiles/example/thresholds/v1.yaml` is an **uncalibrated placeholder** in `XTS`, the currency code reserved for testing.
- A later version holds tier 1's and tier 3's per-band operating points read off gold by the Wilson rule (`training/operating_points.py`, procedure in `docs/runbooks/reference-data-changes.md`), tied to the bundle pair it was scored with, with tau2 carried from the version before. A band whose target no threshold meets holds 1.0, the bound the schema and the Postgres `CHECK` allow, which still admits an answer calibrated to exactly 1.0, so that band's note counts how many tune answers reach it. Which versions a deployment's pack carries, and which bundles each holds for, belongs in that pack's own guide.

Five things to know before touching this:

- **`admit` is the load-bearing part.** The cache is keyed by normalized description alone, so a cached answer accepted under a lenient band would otherwise be inherited by a high-value item that never met its own bar - defeating the feature in the path carrying 85-90% of traffic. `thresholds/tests/test_routing.py::test_the_documented_defeat_scenario_is_prevented` encodes exactly that case; if it ever fails, the feature is broken even though everything else passes.
- **`admission_reason` is the one implementation; `admit` reads it as a boolean.** A refusal is either `"weak"` (the confidence misses this item's band) or `"context"` (the entry was computed from different inputs), and the two are reported apart because they call for opposite responses: weak means the bands are working, context means the fingerprint keys are too narrow for the traffic. `CacheLayer` counts them separately for that reason. Its review-tier short-circuit sits **above** the context check, so a human verdict is admitted even when the fingerprints disagree; moving the context check first reads as the natural ordering and silently changes that, which `test_reviewed_entries_admit_even_when_context_differs` catches.
- **Never compare a confidence against another tier's threshold.** The tiers' scales are not comparable. `admit` dispatches on the tier that produced the entry, and both directions of that mistake are covered by tests.
- **Monetary bounds are `Decimal`, never `float`.** A line valued exactly at a band boundary must resolve to the higher band, and a boundary is precisely where two acceptance policies meet.
- **Validation runs at load time, not read time**, which is why `resolve_thresholds` is a plain range lookup with no defensive fallback. Add new invariants to `validate_policy`, not to the resolver.

Fail-safe vs fail-fast is deliberate and asymmetric: an unusable *value* (absent, unparseable, negative, foreign currency) falls back to `unknown_value_band`, because that is a data condition. An unrecognised *tier* raises, because that is a bug, and silently declining to admit would show up as a 100% cache-miss slowdown rather than as the defect it is.

**The unusable-value fallback is the policy's answer, not the strictest one, and `--strict-unknown-value` is how a run asks for the strictest.** The first shipped policy once named `critical` for it, which meant a source carrying no line values had every item held to tau1 0.90: measured on a 220,288-row file, 99.7% escalated where 11.0% of the same rows cleared 0.70. That is a statement about the policy rather than about the model, and it makes such a source unusable rather than cautious. So the policy names `standard`, and the flag selects the policy's highest-value band for a caller who would rather a missing value cost escalation than acceptance. The flag resolves to a band the policy already declares, so a strict run cannot hold an item to a bar the policy never stated.

The Postgres tables are built - `PostgresReferenceStore` in `einvoice/adapters/postgres/reference.py`. Built: `einvoice threshold-policy load`, `promote` and `reapply`. `simulate` is descoped by decision and not built; `reapply`'s dry run answers the one question it would have been asked most, how many held items a policy would release, from what is stored. Tier 1's per-band operating points are read from the gold set, as the design specifies, by `training/operating_points.py` into a new policy version in the pack. This layer's rules stay pure Python either way; only the storage needs a database.

**A policy whose description or any band note says `PLACEHOLDER` fails `validate_policy`**, so every command that takes a policy refuses it, the worker and `threshold-policy load` included.
A pack ships one to stand for a version whose taus are still to be read off gold, which no command may then run by mistake; the check lives in validation rather than in `reapply` alone because the worker reads its policy from a file, never from the promoted version.

**`threshold-policy reapply` replays the cascade's tier loop over stored answers, never the cascade itself** (`einvoice/jobs/reapply.py`, `docs/runbooks/reapply-threshold-policy.md`).
`decide` resolves the band with `resolve_thresholds` and walks `TIER_ORDER` with `admissible`, the two pieces the cascade uses, so it cannot compare a confidence against another tier's tau or accept an abstention; the prelude does not run, because an item reaches `LOW_CONFIDENCE` only after it.
It only ever moves `LOW_CONFIDENCE` to `DONE`: a stricter policy never holds a settled item again, since a held item is one nobody has acted on and a settled one may already be downstream.
`--model-version` exists because a tau describes one model's calibration: answers stored by another model are counted `version_mismatch` and left held.

Three promotion rules are invisible in the signatures and worth stating for exactly that reason:

- **The two cache rules point in opposite directions.** `taxonomy promote` invalidates the cache in full by default, because the label space every cached answer was produced against has changed; `--no-cache-invalidation` skips it. `threshold-policy promote` never invalidates under any flag, because a new policy makes no cached answer wrong, only possibly insufficient, and the admission check recomputes that per lookup. Discarding a valid cache on a policy change would make operators reluctant to tune the bands, which is the property the value-band feature rests on.
- **The invalidation runs before the promotion, not after.** The cache and the reference store are separate adapters and cannot share a transaction, so one goes first. An invalidation failing after a successful promotion serves old-label-space entries under the new taxonomy; a promotion failing after a successful invalidation costs only a cold cache. `test_a_failed_promotion_leaves_a_cold_cache_rather_than_a_stale_one` pins it.
- **The two promotions take different advisory lock names.** Policy promotion uses its own, because what must not overlap is two policy promotions racing over which version is current - a classify batch resolved its policy at job start and is unaffected. Sharing the taxonomy lock would block classify for no reason.
