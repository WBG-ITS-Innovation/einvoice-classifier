ALTER TABLE classification_cache
    ADD COLUMN normalization TEXT NOT NULL DEFAULT 'unrecorded';

ALTER TABLE classification_cache ALTER COLUMN normalization DROP DEFAULT;

ALTER TABLE classification_cache DROP CONSTRAINT classification_cache_pkey;

ALTER TABLE classification_cache
    ADD PRIMARY KEY (normalization, normalized_description);

CREATE INDEX idx_cache_normalized_description
    ON classification_cache (normalized_description);
