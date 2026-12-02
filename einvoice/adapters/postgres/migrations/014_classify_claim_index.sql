-- The classify claim takes PENDING items oldest first. Without an index that
-- holds only PENDING rows the planner walks idx_items_arrived_at from the
-- oldest row and filters by state, reading past every item already
-- classified: a chunk took 0.89 s at the start of a 15.25M-line replay and
-- 4.43 s at its end. This index holds exactly the claimable rows, so an item
-- leaves it the moment it is claimed and the claim's cost stays flat.
-- The claim spells its state as a literal, as 011's export query does: the
-- planner proves a query's predicate implies a partial index's only from
-- constants, never through a bound array parameter, and a generic plan has
-- nothing but the parameter. test_classify_claim_cost_is_flat holds both.
CREATE INDEX idx_items_pending_claim ON invoice_items (arrived_at)
    WHERE state = 'PENDING';
