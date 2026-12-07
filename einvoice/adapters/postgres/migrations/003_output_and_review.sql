-- The pipeline's contract with everything downstream. Structurally separate
-- from `invoice_items`, which the design calls private to the pipeline: an
-- internal state table is free to change shape, and a published contract is not.
CREATE TABLE classified_items_output (
    invoice_id               TEXT NOT NULL,
    line_no                  INT NOT NULL,
    final_category           TEXT,
    final_confidence         DOUBLE PRECISION,
    final_source             TEXT,
    state                    item_state NOT NULL,
    taxonomy_version         TEXT NOT NULL,
    threshold_policy_version TEXT NOT NULL,
    threshold_band_id        TEXT NOT NULL,
    finalized_at             TIMESTAMPTZ NOT NULL,

    -- Provenance for a corrected line. One row per item means a review
    -- overwrites the pipeline's answer, and without these a downstream figure
    -- would change between two reads with nothing to explain it. A consumer
    -- reconciling totals over time needs the change to carry its reason.
    reviewed_at              TIMESTAMPTZ,
    reviewed_by              TEXT,
    superseded_category      TEXT,
    superseded_confidence    DOUBLE PRECISION,

    PRIMARY KEY (invoice_id, line_no)
);

-- Granted explicitly rather than relying on the default privileges 002 sets:
-- those are recorded per granting role, so they only reach this table if this
-- migration happens to run as the same role that ran 002.
GRANT SELECT ON classified_items_output TO einvoice_readonly;

-- When this item was last handed to a sink. NULL means never. An item is
-- owed a sink when it was never exported, or when it was reviewed after it
-- was exported: `finalized_at` is sticky and does not move when a human
-- overrides the result, so a marker compared against it alone would publish
-- the original answer forever.
ALTER TABLE invoice_items ADD COLUMN exported_at TIMESTAMPTZ;

-- The never-exported half of the export scan. One of two branches: an item
-- exported once but since reviewed also needs re-emitting, which this
-- predicate excludes on purpose - see idx_items_re_export below.
CREATE INDEX idx_items_unexported ON invoice_items (finalized_at)
    WHERE exported_at IS NULL;

-- The re-export half of the export scan. A review is the only thing that can
-- move an already-exported item's answer, so this stays small: one entry per
-- reviewed item, not one per exported item. Without it the scan falls back to
-- reading the whole table, since a bitmap OR needs an index on both branches.
CREATE INDEX idx_items_re_export ON invoice_items (finalized_at)
    WHERE exported_at IS NOT NULL AND reviewed_at IS NOT NULL;

-- One example per item, so a harvest pass over an item it already took adds
-- nothing. `reviewed_examples.item_id` is ON DELETE SET NULL, so a purged item
-- leaves its example behind with a NULL key: the constraint is partial to let
-- those coexist, since NULLs are distinct under a plain unique index but this
-- states the intent rather than relying on it.
CREATE UNIQUE INDEX idx_reviewed_examples_item ON reviewed_examples (item_id)
    WHERE item_id IS NOT NULL;
