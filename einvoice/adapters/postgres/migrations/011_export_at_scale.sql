-- The export scan read idx_items_unexported, whose predicate is only
-- `exported_at IS NULL`: an item waiting in AWAITING_TIER3 already carries the
-- finalized_at tier 1 gave it, so that index held the whole tier-3 backlog as
-- well as the items actually owed, and a batch walked past every one of them.
-- idx_items_re_export held every exported item ever reviewed, owed or not.
-- Both are replaced by indexes holding exactly what a sink is owed, so an item
-- leaves its index the moment it is exported.
DROP INDEX IF EXISTS idx_items_unexported;
DROP INDEX IF EXISTS idx_items_re_export;

-- Never exported and finished. The state list is TERMINAL_STATES spelled in
-- ItemState's declaration order, and the export query spells it identically:
-- a partial index is used only when the planner can prove the query's
-- predicate implies the index's, which it cannot do through a bound array
-- parameter. test_the_owed_new_index_names_exactly_the_terminal_states keeps
-- this list and TERMINAL_STATES from drifting apart.
CREATE INDEX idx_items_owed_new ON invoice_items (finalized_at, id)
    WHERE exported_at IS NULL
      AND state IN ('DONE', 'LOW_CONFIDENCE', 'UNCLASSIFIABLE_NUMERIC',
                    'OUT_OF_SCOPE', 'FAILED', 'REVIEWED');

-- Exported once, then reviewed: the only way an exported item's answer can
-- change. A NULL on either side makes the comparison NULL, so an item never
-- exported or never reviewed is not in it.
CREATE INDEX idx_items_owed_review ON invoice_items (exported_at, id)
    WHERE reviewed_at > exported_at;
