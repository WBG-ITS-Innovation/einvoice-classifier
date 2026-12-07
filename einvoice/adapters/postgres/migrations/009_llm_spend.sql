-- One row per reservation against the LLM tier's monthly spend cap. A row is
-- live while `settled_at` is NULL and it is younger than the caller's
-- staleness window; once settled, `actual_usd` counts against its period for
-- good. NUMERIC rather than DOUBLE PRECISION so ten reservations of 0.10 sum
-- to exactly the 1.00 cap they fill.
CREATE TABLE llm_spend (
    id          TEXT PRIMARY KEY,
    period      TEXT NOT NULL,
    amount_usd  NUMERIC NOT NULL,
    actual_usd  NUMERIC,
    created_at  TIMESTAMPTZ NOT NULL,
    settled_at  TIMESTAMPTZ,

    CHECK (period ~ '^[0-9]{4}-(0[1-9]|1[0-2])$'),
    CHECK (amount_usd >= 0 AND (actual_usd IS NULL OR actual_usd >= 0)),
    CHECK ((actual_usd IS NULL) = (settled_at IS NULL))
);

CREATE INDEX idx_llm_spend_period ON llm_spend (period, created_at);

-- Granted explicitly rather than relying on the default privileges 002 sets:
-- those are recorded per granting role, so they only reach this table if this
-- migration happens to run as the same role that ran 002.
GRANT SELECT ON llm_spend TO einvoice_readonly;
