ALTER TYPE item_state ADD VALUE IF NOT EXISTS 'OUT_OF_SCOPE' AFTER 'UNCLASSIFIABLE_NUMERIC';

ALTER TABLE invoice_items
    ADD COLUMN intake_rules_version TEXT,
    ADD COLUMN intake_rule          TEXT,
    ADD COLUMN out_of_scope_reason  TEXT,
    ADD CONSTRAINT invoice_items_out_of_scope_has_a_reason
        CHECK (state::text <> 'OUT_OF_SCOPE' OR out_of_scope_reason IS NOT NULL),
    ADD CONSTRAINT invoice_items_a_reason_means_out_of_scope
        CHECK (out_of_scope_reason IS NULL OR state::text IN ('OUT_OF_SCOPE', 'REVIEWED'));

ALTER TABLE classified_items_output
    ADD COLUMN intake_rules_version           TEXT,
    ADD COLUMN intake_rule                    TEXT,
    ADD COLUMN out_of_scope_reason            TEXT,
    ADD COLUMN superseded_out_of_scope_reason TEXT,
    ADD CONSTRAINT output_out_of_scope_has_a_reason
        CHECK (state::text <> 'OUT_OF_SCOPE' OR out_of_scope_reason IS NOT NULL),
    ADD CONSTRAINT output_a_reason_means_out_of_scope
        CHECK (out_of_scope_reason IS NULL OR state::text = 'OUT_OF_SCOPE');
