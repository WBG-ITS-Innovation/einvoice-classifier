-- The items `threshold-policy reapply` walks: every unreviewed LOW_CONFIDENCE
-- item, in id order, so a run reads each batch as one range of this index and
-- resumes from the last id it saw. idx_items_review_queue holds the same rows
-- but is keyed by line_value, which repeats, so it cannot carry a keyset
-- cursor; without this index each batch either walks the primary key past
-- every other item or sorts the whole held set again.
CREATE INDEX idx_items_held_low_confidence ON invoice_items (id)
    WHERE state = 'LOW_CONFIDENCE' AND reviewed_at IS NULL;
