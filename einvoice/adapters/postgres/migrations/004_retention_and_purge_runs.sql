-- One row per target per pass. Not a kind on `audit_entries`: a purge deletes
-- from that table, so a record kept there is pruned by a later run of the job
-- that wrote it. Kept indefinitely - the record of a deletion has to outlive
-- the shortest thing it records.
CREATE TABLE purge_runs (
    id          BIGSERIAL PRIMARY KEY,
    -- TEXT, not UUID: the RetentionLog port makes no promise about run_id's
    -- shape, only that a caller supplies one - the conformance suite
    -- exercises record() with plain strings like "run-1" that are not
    -- UUID-shaped, and a stricter column type would reject them.
    run_id      TEXT NOT NULL,
    target      TEXT NOT NULL,
    -- The configured window and the instant it resolved to, both stored, so a
    -- row explains itself after the configuration has since changed.
    retention   INTERVAL NOT NULL,
    cutoff      TIMESTAMPTZ NOT NULL,
    deleted     BIGINT NOT NULL,
    -- Rows past their window this pass declined to delete. Non-zero only where
    -- the target has an admission rule; items are the only one today.
    retained    BIGINT NOT NULL DEFAULT 0,
    chunks      INT NOT NULL DEFAULT 1,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CHECK (deleted >= 0 AND retained >= 0 AND chunks >= 0)
);

CREATE INDEX idx_purge_runs_target_time ON purge_runs (target, occurred_at DESC);

-- Granted explicitly rather than relying on the default privileges 002 sets:
-- those are recorded per granting role, so they only reach this table if this
-- migration happens to run as the same role that ran 002.
GRANT SELECT ON purge_runs TO einvoice_readonly;

-- The retention scan's index. COALESCE is opaque to the planner, so an index on
-- either column alone cannot serve the predicate, and a chunked delete repeats
-- the scan once per chunk. Composite rather than partial on state: the scan
-- filters with a runtime array parameter, and the planner cannot prove that
-- implies a `state IN (...)` index predicate, so a partial index is never
-- chosen.
CREATE INDEX idx_items_retention
    ON invoice_items (state, (COALESCE(finalized_at, arrived_at)));

-- The complement of idx_landing_unconsumed: ingest reads rows with no
-- `ingested_at`, retention reads the ones that have one. `IS NOT NULL` is a
-- literal in the query, so this partial predicate is provable.
CREATE INDEX idx_landing_consumed ON ecf_landing (loaded_at)
    WHERE ingested_at IS NOT NULL;

CREATE INDEX idx_output_finalized ON classified_items_output (finalized_at);

-- audit_entries is indexed on (kind, id); the retention scan filters on time
-- across every kind. command_runs already has (started_at DESC), which serves
-- an ascending range read backwards.
CREATE INDEX idx_audit_entries_time ON audit_entries (occurred_at);
