CREATE TYPE item_state AS ENUM (
    'PENDING', 'PROCESSING', 'AWAITING_TIER3', 'TIER3_PROCESSING',
    'DONE', 'LOW_CONFIDENCE', 'UNCLASSIFIABLE_NUMERIC', 'FAILED', 'REVIEWED'
);

CREATE TABLE ecf_landing (
    landing_id        BIGSERIAL PRIMARY KEY,
    invoice_id        TEXT NOT NULL,
    line_no           INT NOT NULL,
    description       TEXT NOT NULL,
    line_value        NUMERIC(18,2),
    currency          TEXT,
    context           JSONB NOT NULL DEFAULT '{}'::jsonb,
    loaded_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Owned by the pipeline; NULL means not yet consumed.
    ingested_at       TIMESTAMPTZ
);

-- Ingest scans only unconsumed rows, so the index stays small as the table grows.
CREATE INDEX idx_landing_unconsumed ON ecf_landing(landing_id) WHERE ingested_at IS NULL;

CREATE TABLE invoice_items (
    id                        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    invoice_id                TEXT NOT NULL,
    line_no                   INT NOT NULL,
    description               TEXT NOT NULL,
    normalized_description    TEXT NOT NULL,
    is_numeric_only           BOOLEAN NOT NULL,
    line_value                NUMERIC(18,2),
    currency                  TEXT,
    context                   JSONB NOT NULL DEFAULT '{}'::jsonb,
    state                     item_state NOT NULL DEFAULT 'PENDING',
    arrived_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
    processing_started_at     TIMESTAMPTZ,
    retry_count               INT NOT NULL DEFAULT 0,
    error_message             TEXT,
    final_category            TEXT,
    final_confidence          DOUBLE PRECISION,
    final_source              TEXT,
    tier1_model_version       TEXT,
    tier2_model_version       TEXT,
    tier3_model_version       TEXT,
    taxonomy_version          TEXT,
    -- No foreign key to threshold_policies: a job may run from a policy file
    -- whose version was never loaded here, and a key would reject a valid result.
    threshold_policy_version  TEXT,
    threshold_band_id         TEXT,
    -- The bar itself, not just its name, so the row is a self-contained record of
    -- what this item was held to even if the policy is gone.
    threshold_tau1            DOUBLE PRECISION,
    threshold_tau2            DOUBLE PRECISION,
    threshold_tau3            DOUBLE PRECISION,
    reviewed_category         TEXT,
    reviewed_by               TEXT,
    reviewed_at               TIMESTAMPTZ,
    reviewer_note             TEXT,
    finalized_at              TIMESTAMPTZ,

    UNIQUE (invoice_id, line_no)
);

CREATE INDEX idx_items_state           ON invoice_items(state);
CREATE INDEX idx_items_arrived_at      ON invoice_items(arrived_at);
CREATE INDEX idx_items_normalized_desc ON invoice_items(normalized_description);
CREATE INDEX idx_items_processing_stuck ON invoice_items(processing_started_at)
    WHERE state IN ('PROCESSING', 'TIER3_PROCESSING');
CREATE INDEX idx_items_tier3_queue     ON invoice_items(line_value DESC NULLS FIRST)
    WHERE state = 'AWAITING_TIER3';
CREATE INDEX idx_items_review_queue    ON invoice_items(line_value DESC NULLS FIRST)
    WHERE state = 'LOW_CONFIDENCE';

CREATE TABLE predictions_log (
    id                       BIGSERIAL PRIMARY KEY,
    item_id                  UUID NOT NULL REFERENCES invoice_items(id) ON DELETE CASCADE,
    tier                     TEXT NOT NULL,
    attempt                  INT NOT NULL DEFAULT 1,
    -- Nullable: an out-of-band append knows its tier and predictions but not the
    -- versions in force. record_result populates them.
    model_version            TEXT,
    taxonomy_version         TEXT,
    threshold_policy_version TEXT,
    threshold_band_id        TEXT,
    predictions              JSONB NOT NULL,
    produced_at              TIMESTAMPTZ NOT NULL DEFAULT now(),

    UNIQUE (item_id, tier, attempt)
);

CREATE INDEX idx_predictions_log_item      ON predictions_log(item_id);
CREATE INDEX idx_predictions_log_tier_time ON predictions_log(tier, produced_at);

CREATE TABLE classification_cache (
    normalized_description    TEXT PRIMARY KEY,
    category                  TEXT NOT NULL,
    confidence                DOUBLE PRECISION NOT NULL,
    source_tier               TEXT NOT NULL,
    context_fingerprint       TEXT,
    -- Key names only. No context values are stored, so no taxpayer data enters
    -- the cache beyond the description already keying it.
    context_keys              TEXT[] NOT NULL DEFAULT '{}',
    model_versions            JSONB NOT NULL DEFAULT '{}'::jsonb,
    taxonomy_version          TEXT,
    cached_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    hit_count                 BIGINT NOT NULL DEFAULT 0,
    last_hit_at               TIMESTAMPTZ
);

CREATE INDEX idx_cache_taxonomy_version ON classification_cache(taxonomy_version);
CREATE INDEX idx_cache_source_tier      ON classification_cache(source_tier);
CREATE INDEX idx_cache_cached_at        ON classification_cache(cached_at);

CREATE TABLE taxonomy_versions (
    version        TEXT PRIMARY KEY,
    released_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    description    TEXT,
    category_count INT NOT NULL,
    is_current     BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE UNIQUE INDEX idx_taxonomy_one_current
    ON taxonomy_versions(is_current) WHERE is_current = TRUE;

CREATE TABLE taxonomy_categories (
    version     TEXT NOT NULL REFERENCES taxonomy_versions(version) ON DELETE CASCADE,
    category_id TEXT NOT NULL,
    parent_id   TEXT,
    name        TEXT NOT NULL,
    description TEXT,
    source_code INT,
    PRIMARY KEY (version, category_id)
);

CREATE TABLE threshold_policies (
    version            TEXT PRIMARY KEY,
    released_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    description        TEXT,
    currency           TEXT NOT NULL,
    unknown_value_band TEXT NOT NULL,
    is_current         BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE UNIQUE INDEX idx_threshold_policy_one_current
    ON threshold_policies(is_current) WHERE is_current = TRUE;

CREATE TABLE threshold_bands (
    policy_version TEXT NOT NULL REFERENCES threshold_policies(version) ON DELETE CASCADE,
    band_id        TEXT NOT NULL,
    min_value      NUMERIC(18,2) NOT NULL,
    max_value      NUMERIC(18,2),
    tau1           DOUBLE PRECISION NOT NULL,
    tau2           DOUBLE PRECISION NOT NULL,
    tau3           DOUBLE PRECISION NOT NULL,
    notes          TEXT,

    PRIMARY KEY (policy_version, band_id),
    CHECK (max_value IS NULL OR max_value > min_value),
    CHECK (tau1 BETWEEN 0 AND 1 AND tau2 BETWEEN 0 AND 1 AND tau3 BETWEEN 0 AND 1)
);

-- One table for both taxonomy and policy history: ReferenceStore.changes() returns
-- them together, and two tables would need a union on every read.
CREATE TABLE reference_changes (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    version     TEXT NOT NULL,
    action      TEXT NOT NULL,
    actor       TEXT,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    notes       TEXT
);

CREATE INDEX idx_reference_changes_time ON reference_changes(occurred_at);

-- AuditLog is one table keyed by kind rather than one table per event type, because
-- the port must accept an unrecognised kind without a schema change.
CREATE TABLE audit_entries (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_audit_entries_kind_time ON audit_entries(kind, id);

CREATE TABLE command_runs (
    id            BIGSERIAL PRIMARY KEY,
    command       TEXT NOT NULL,
    arguments     JSONB NOT NULL DEFAULT '{}'::jsonb,
    actor         TEXT NOT NULL,
    trigger       TEXT NOT NULL,
    image_tag     TEXT,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    exit_status   INT,
    error_message TEXT
);

CREATE INDEX idx_command_runs_time  ON command_runs(started_at DESC);
CREATE INDEX idx_command_runs_human ON command_runs(started_at DESC) WHERE trigger = 'human';

CREATE TABLE reviewed_examples (
    id                     BIGSERIAL PRIMARY KEY,
    item_id                UUID REFERENCES invoice_items(id) ON DELETE SET NULL,
    normalized_description TEXT NOT NULL,
    final_category         TEXT NOT NULL,
    taxonomy_version       TEXT NOT NULL,
    source                 TEXT NOT NULL,
    reviewer               TEXT,
    reviewed_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    notes                  TEXT
);

CREATE INDEX idx_reviewed_taxonomy ON reviewed_examples(taxonomy_version, final_category);
