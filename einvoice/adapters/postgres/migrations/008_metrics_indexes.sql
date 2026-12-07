CREATE INDEX idx_items_finalized ON invoice_items (finalized_at);
CREATE INDEX idx_items_reviewed ON invoice_items (reviewed_at) WHERE reviewed_at IS NOT NULL;
