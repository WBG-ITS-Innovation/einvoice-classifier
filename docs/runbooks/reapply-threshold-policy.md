# Re-applying a threshold policy to items already held for review

`einvoice threshold-policy reapply` re-decides items a threshold policy sent to `LOW_CONFIDENCE`, under a new policy, from the answers the tiers already gave.
It runs no model: every tier's ranked answer is kept in `predictions_log`, so the decision the cascade would have made under the new policy can be made again from what is stored.
Use it when a policy's bar turns out to have been set where a tier could never clear it (a tau of 1.0 in a band, say) and a backlog of held items has built up behind it.

## What it does, and what it does not

For each unreviewed `LOW_CONFIDENCE` item, in id order, it:

- resolves the item's band under the new policy from the item's own line value and currency, exactly as the cascade does (`--strict-unknown-value` selects the strictest band for an unusable value, as it does for `classify`);
- replays the tiers in cascade order, tier 1, tier 2, tier 3, over each tier's latest stored answer, and takes the first whose top answer is not an abstention and whose confidence reaches that tier's tau in the band;
- moves an item that qualifies to `DONE` with that answer's category and confidence, `final_source` naming the tier, and the new policy's version, band and three taus recorded on the row, as if the tier had cleared its bar when it answered.

Because the tiers are replayed in order, a policy that only lowers tau3 gives the same result as a tier-3-only replay, and one that also lowers tau1 gives tier 1's answer where the cascade would have.
A tier's confidence is only ever compared with that tier's own tau.

It does not:

- touch any other item: a `DONE` item never goes back to review under a stricter policy, and an item a reviewer has already decided or ruled out of scope is never offered;
- write cache entries: a later line with the same description reaches the tiers again and is decided under whatever policy is current then;
- change the policy new arrivals are held to: step 6 does that.

Each moved item gets a new `finalized_at`, the moment its decision was recorded, and is owed a sink again, so the worker's output job, or `einvoice output`, republishes it through the normal export with nothing else to run.
Its rows in `predictions_log` have `escalated` recomputed from the new `final_source`, the same definition migration 012's backfill used, so the dashboard counts the tier that now answers it as having accepted it.

## Before you start

- **Migration 013 is applied.** `013_held_low_confidence.sql` adds `idx_items_held_low_confidence`, the index the command walks.
  `CREATE INDEX` holds a lock that blocks writes to `invoice_items` while it builds, so the worker waits that long; measured below.
- **The policy was read off gold, for the model whose answers are stored.** The next section is how.
  A policy file whose description or any band note still says `PLACEHOLDER` fails validation, so this command, `threshold-policy load`, the worker and every other command that takes a policy refuse it.

## Choosing the threshold

A tau is a precision on the hand-labelled gold set: it is the confidence at which the answers a tier gives are right often enough for that band.
It is not chosen by looking at how many held items it would release; the dry run in step 3 reports that, after the choice is made.
Both routes below use `python -m training.operating_points`, and [reference-data-changes.md](reference-data-changes.md) ("Retuning the Threshold Bands") is the full procedure.
`select` picks, on gold's tune half, the lowest tau whose 95% Wilson lower bound on precision meets the band's target, reads each tau3 on what that band's tau1 leaves, and reports the test half at the chosen point.

### Route 1: keep the scoring, lower the tier-3 target

When the bundle and model the deployment runs are the pair the current policy was read for, the scored gold file from that reading already holds tier 3's answer and confidence for every gold line, so no scoring is needed again.
`--tau3-target BAND=PRECISION` reads that band's tau3 against a lower target while tau1 keeps the band's own:

```bash
python -m training.operating_points select \
  --scored <data-dir>/operating-points/scored.jsonl \
  --base-policy <pack>/thresholds/<current>.yaml --version <new> \
  --tau3-target low=0.80 --tau3-target standard=0.80 \
  --provenance "Scored: tier-1 bundle <version>, tier-3 model <version>, intake rules <version>." \
  --out <pack>/thresholds/<new>.yaml --report <data-dir>/operating-points/report-<new>.json
```

What a target means for accuracy: the band's tier-3 answers are right at least that often on gold, with 95% confidence, so a target of 0.80 accepts up to one wrong category in five, where the defaults (0.85, 0.90, 0.95, 0.97 from `low` to `critical`) accept one in seven down to one in thirty-three.
A band where tier 3 does not meet the lowered target either keeps tau3 1.0 and goes on holding its items for review.
Read the report's `test` figures, not only `tune`: the test half was not used to choose, so it is the honest estimate, and a test precision well under the target is a reason to raise the target back.
Lowering a target is a decision about how much error the tax authority accepts in exchange for fewer lines to review, and it is theirs to take; this repository only measures it.

### Route 2: score tier 3 on gold again, then select

Score again whenever the tier-3 model that answered the held items is not the one the existing scored file was produced with, or no scored file exists:

```bash
python -m training.operating_points score \
  --gold <data-dir>/gold.jsonl --split <data-dir>/gold-split.json \
  --tier1-model <tier-1 bundle> --tier3-model <tier-3 model> \
  --intake-rules <pack>/intake_rules/<version>.yaml \
  --out <data-dir>/operating-points/scored-<new>.jsonl
```

then `select` as in route 1, with or without `--tau3-target`.
For the LLM tier 3, `score` takes `--tier3-answers` from labelling runs instead of a model, and calls none.
The points hold for that pair alone, so pass `reapply` the version of the model they were read for (step 3): an item tier 3 answered with any other model is left held and counted as `version_mismatch`.

## The procedure

1. **Write the new version**, by route 1 or route 2, and replace its description with the figures it was read from; remove any `PLACEHOLDER` marker.
2. **Load it**, which stores it without making it current:

   ```bash
   einvoice threshold-policy load --file <pack>/thresholds/<new>.yaml
   ```

3. **Dry run.** Nothing is written; the counts are per band of the new policy, and say how many items stay held and how many each tier would settle:

   ```bash
   einvoice threshold-policy reapply --policy <pack>/thresholds/<new>.yaml \
     --model-version tier3=<tier-3 model version>
   ```

   ```
   threshold policy v6 over unreviewed LOW_CONFIDENCE items (dry run, nothing written)
     held under v4: 1,449,792
     band             LOW_CONFIDENCE ->       items
     standard         DONE via tier3         ...
     standard         LOW_CONFIDENCE         ...
   scanned 1,449,792; qualify ...; rerun with --apply to move them
   ```

   `held under` names the policy each item was held under.
   `version_mismatch` counts items whose qualifying answer came from another model than `--model-version` names; `no_predictions` counts items with no stored answer at all.
   A dry run reads every held item once, in batches of `--batch` (1,000), and takes a few minutes per million.
4. **Apply**, with the same arguments and `--apply`:

   ```bash
   einvoice threshold-policy reapply --policy <pack>/thresholds/<new>.yaml \
     --model-version tier3=<tier-3 model version> --apply
   ```

   Each batch commits on its own, so the worker keeps running alongside it, and stopping the command loses nothing: run it again and it starts over, finding only the items still held.
   `--limit N` stops after N items and prints the cursor to resume from with `--after`.
5. **Let the export republish them.** The worker's output job drains the moved items in its next rounds; with no worker, run `einvoice output` until it offers nothing.
6. **Run new arrivals under it too.** The worker holds items to the policy file `EINVOICE_POLICY` names, read once when it starts, so point that variable at the new file and restart the worker; promote the version as well, so the store records which one is current:

   ```bash
   einvoice threshold-policy promote --version <new>
   ```

   Promotion never touches the cache.
   Until the worker restarts, items it settles are still held to the old policy, and a second `reapply` run afterwards picks up any it held in the meantime.

## Running it alongside the worker

The command and the worker never move the same item twice.
`resettle` only moves an item that is still `LOW_CONFIDENCE` and unreviewed when its batch is written, so a reviewer's decision landing between the read and the write wins, and the item is reported as `moved on before the write`.
The export reads a batch, hands it to the sink, then marks it exported; a reapply or a review landing between those two steps changes the item's state, and the mark only applies to an item still in the state the export read, so the changed item stays owed and goes out in the next round.
Before this command that window was open: a review landing there was marked exported with its old answer and never published.

## What it records

- **On each moved item**: state `DONE`, `final_category`, `final_confidence`, `final_source` (the tier), `threshold_policy_version`, `threshold_band_id`, `threshold_tau1`/`2`/`3`, a new `finalized_at`, and `exported_at` cleared; the model versions it was answered with are unchanged.
- **In `audit_entries`**: one `threshold_reapply` per applied batch, listing each item it moved with its tier, band and category, and one `threshold_reapply_run` with the run's totals and counts per band; a dry run records nothing.
- **In `command_runs`**: the invocation, as for every command.

There is no command to reverse it: a later policy cannot hold a `DONE` item again.
The `threshold_reapply` entries name every item a run moved, which is what a manual reversal would start from.

## Migration 013 at scale

The index build reads `invoice_items` once and sorts the ids of the held items, and the worker's writes to `invoice_items` wait for it; ingest from `invoice_landing` does not.
Measured on one laptop, Postgres 17, with the scale suite's synthetic mix (`einvoice.tests.scale.load`):

| Part | Measured |
|---|---:|
| Reading a 15M-item table, 3.7 GB, with nothing held | 2.7 to 3.4 s |
| Sorting 2.75M held ids into the index | 1.0 s, 83 MB |

So a 15M-item deployment holding 2.75M items locks writes for a few seconds; a table that is not in memory, or a slower disk, takes longer, roughly in proportion to the table's size on disk.
