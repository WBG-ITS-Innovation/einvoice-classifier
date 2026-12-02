-- Dashboard rollups. Every dashboard figure over invoice_items and
-- predictions_log used to aggregate the whole table on each page load. Now
-- statement-level triggers append signed deltas to metric_deltas, a worker
-- chore folds them into metric_rollup, and metric_window sums both, so a read
-- is exact and current without scanning either table. Deltas are only ever
-- inserted, so two writers never wait on each other's counters.
--
-- One row per (metric, bucket, key). A bucket is the UTC hour of the row's
-- timestamp, or its UTC day once older than metric_hourly_horizon(): the fold
-- compacts aged hours into days so an all-time read stays small.
--   items       arrived_at    [metric_state(state), final_source, threshold_band_id]
--   finalized   finalized_at  [final_source, final_category, reviewed_category]
--   versions    finalized_at  [component, version]; last_seen only ever rises
--   predictions produced_at   [tier, bin, escalated]; total sums the top
--                             non-abstained confidence, bin is null without one
--
-- Both counted tables are locked first, in the order record_result writes
-- them, and held until this migration commits, so no write lands between the
-- triggers starting and the backfill's counts being taken. Each lock is the
-- strongest this file needs on that table, taken at once: DROP INDEX needs
-- ACCESS EXCLUSIVE on invoice_items and the ALTER the same on predictions_log.
-- A lock taken later by the statement needing it would hold predictions_log
-- while waiting on invoice_items, the reverse of a live record_result, which
-- holds invoice_items and then inserts its predictions: a deadlock.
LOCK TABLE invoice_items IN ACCESS EXCLUSIVE MODE;
LOCK TABLE predictions_log IN ACCESS EXCLUSIVE MODE;

-- Nothing reads invoice_items by finalized_at alone any more: the dashboard
-- reads the rollup and the export reads idx_items_owed_new. Kept, it lured the
-- export's never-exported branch off idx_items_owed_new mid-drain at 2M rows,
-- and cost a write per finalized item and about 600 MB at 15M rows.
DROP INDEX IF EXISTS idx_items_finalized;

CREATE TABLE metric_rollup (
    metric    TEXT NOT NULL,
    hour      TIMESTAMPTZ NOT NULL,
    key       TEXT[] NOT NULL,
    items     BIGINT NOT NULL,
    total     DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_seen TIMESTAMPTZ,
    PRIMARY KEY (metric, hour, key)
);

-- The rows compaction still has to visit: every bucket that is not a whole
-- day. Without it the fold reads the whole rollup every minute to find them.
CREATE INDEX idx_metric_rollup_hourly ON metric_rollup (hour)
    WHERE (hour AT TIME ZONE 'UTC')::time <> '00:00';

-- No key and no index: a writer's insert takes no lock another writer or the
-- fold can wait on, and the fold empties the table every minute. Every window
-- read scans it whole, so it is vacuumed and analyzed by a fixed count of rows
-- rather than a fraction of a size that swings from nothing to a minute's work.
CREATE TABLE metric_deltas (
    metric    TEXT NOT NULL,
    hour      TIMESTAMPTZ NOT NULL,
    key       TEXT[] NOT NULL,
    items     BIGINT NOT NULL,
    total     DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_seen TIMESTAMPTZ
) WITH (
    autovacuum_vacuum_scale_factor = 0,
    autovacuum_vacuum_threshold = 1000,
    autovacuum_vacuum_insert_scale_factor = 0,
    autovacuum_vacuum_insert_threshold = 1000,
    autovacuum_analyze_scale_factor = 0,
    autovacuum_analyze_threshold = 1000
);

GRANT SELECT ON metric_rollup, metric_deltas TO einvoice_readonly;

-- The backlog snapshot chore writes a row a minute, and the dashboard's trend
-- reads them back by kind and time: one range of this index for a bounded
-- window, rather than every snapshot ever taken through (kind, id) or every
-- audit row in the window through occurred_at alone.
CREATE INDEX idx_audit_entries_kind_occurred ON audit_entries (kind, occurred_at);

CREATE FUNCTION metric_hourly_horizon() RETURNS interval
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$ SELECT interval '30 days' $$;

CREATE FUNCTION metric_bucket(moment timestamptz) RETURNS timestamptz
    LANGUAGE sql STABLE PARALLEL SAFE
    AS $$
        SELECT CASE
            WHEN moment < date_trunc('day', now() - metric_hourly_horizon(), 'UTC')
            THEN date_trunc('day', moment, 'UTC')
            ELSE date_trunc('hour', moment, 'UTC')
        END
    $$;

-- A window holds every bucket that starts before `until` and not before the
-- bucket holding `since`: it starts on the hour, or on the day past the
-- horizon, and runs to the end of the bucket holding `until`. NULL leaves that
-- side open. Rollup and unfolded deltas are summed in one statement, so a read
-- sees a fold wholly or not at all.
CREATE FUNCTION metric_window(metric text, since timestamptz, until timestamptz)
    RETURNS TABLE (hour timestamptz, key text[], items bigint, total double precision,
                   last_seen timestamptz)
    LANGUAGE sql STABLE
    AS $$
        SELECT metric_bucket(b.hour), b.key, sum(b.items)::bigint, sum(b.total),
               max(b.last_seen)
          FROM (
                SELECT r.hour, r.key, r.items, r.total, r.last_seen
                  FROM metric_rollup r
                 WHERE r.metric = metric_window.metric
                   AND (metric_window.since IS NULL
                        OR r.hour >= metric_bucket(metric_window.since))
                   AND (metric_window.until IS NULL
                        OR r.hour < metric_window.until + interval '1 day')
                UNION ALL
                SELECT d.hour, d.key, d.items, d.total, d.last_seen
                  FROM metric_deltas d
                 WHERE d.metric = metric_window.metric
                   AND (metric_window.since IS NULL
                        OR d.hour >= metric_bucket(metric_window.since))
                   AND (metric_window.until IS NULL
                        OR d.hour < metric_window.until + interval '1 day')
               ) AS b
         WHERE metric_window.until IS NULL OR metric_bucket(b.hour) < metric_window.until
         GROUP BY 1, 2
        HAVING sum(b.items) <> 0
    $$;

GRANT EXECUTE ON FUNCTION metric_window(text, timestamptz, timestamptz) TO einvoice_readonly;

-- The state an item is counted under: a claimed item stays counted in the
-- queue it was claimed from, so a claim, a release and a janitor requeue move
-- no key and, through the update trigger's WHEN, never call it. A claim moves
-- a whole chunk at once and would otherwise cost a function call per row.
-- How many items are in flight right now is read live instead, from the small
-- set idx_items_processing_stuck indexes. Returns the enum, not text, so it is
-- immutable: enum_out is only stable.
CREATE FUNCTION metric_state(state item_state) RETURNS item_state
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        SELECT CASE state
            WHEN 'PROCESSING' THEN 'PENDING'::item_state
            WHEN 'TIER3_PROCESSING' THEN 'AWAITING_TIER3'::item_state
            ELSE state
        END
    $$;

-- The keys one item row counts under, shared by the triggers and the backfill
-- so the two cannot count differently. One VALUES list rather than a UNION ALL:
-- Postgres 17 inlines both into the caller, and the UNION ALL form then fails
-- to plan with "variable not found in subplan target list". A versions row
-- with no version gets no moment, which is what drops it.
CREATE FUNCTION metric_item_keys(i invoice_items)
    RETURNS TABLE (metric text, hour timestamptz, key text[], seen timestamptz)
    LANGUAGE sql STABLE PARALLEL SAFE
    AS $$
        SELECT k.metric, date_trunc('hour', k.moment, 'UTC'), k.key, k.seen
          FROM (VALUES
                ('items', i.arrived_at,
                 ARRAY[metric_state(i.state)::text, i.final_source, i.threshold_band_id],
                 NULL::timestamptz),
                ('finalized', i.finalized_at,
                 ARRAY[i.final_source, i.final_category, i.reviewed_category], NULL),
                ('versions', CASE WHEN i.tier1_model_version IS NOT NULL THEN i.finalized_at END,
                 ARRAY['tier1', i.tier1_model_version], i.finalized_at),
                ('versions', CASE WHEN i.tier2_model_version IS NOT NULL THEN i.finalized_at END,
                 ARRAY['tier2', i.tier2_model_version], i.finalized_at),
                ('versions', CASE WHEN i.tier3_model_version IS NOT NULL THEN i.finalized_at END,
                 ARRAY['tier3', i.tier3_model_version], i.finalized_at),
                ('versions', CASE WHEN i.intake_rules_version IS NOT NULL THEN i.finalized_at END,
                 ARRAY['intake_rule', i.intake_rules_version], i.finalized_at)
               ) AS k(metric, moment, key, seen)
         WHERE k.moment IS NOT NULL
    $$;

-- Whether this prediction's tier passed the item on: true when the item's
-- final_source is not this tier at the moment the prediction is written, and
-- true with no item. The one definition the insert trigger, the backfill
-- below, metric_store_escalated and `einvoice metrics
-- backfill-escalated` all call.
CREATE FUNCTION metric_escalated(final_source text, tier text) RETURNS boolean
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$ SELECT final_source IS DISTINCT FROM tier $$;

-- Stored on the row, because a purge must take back exactly what was counted
-- and by then the item's final_source may have moved. record_result writes the
-- item before its predictions in one transaction, which is what makes the
-- final_source read here the result's own. Rows that predate this migration
-- keep NULL, which marks them as counted by the backfill below and not yet
-- stored: setting every row here rewrote the whole table under both locks
-- (2,053 s of a 2,133 s run at 15M items). `einvoice metrics backfill-escalated`
-- stores them afterwards, online. Until it has, an item whose final_source
-- moves, or which is deleted, first stores its own from the final_source they
-- were counted under, through metric_store_escalated.
ALTER TABLE predictions_log ADD COLUMN escalated BOOLEAN;

-- The probe first, so an item with nothing left to store runs no UPDATE and
-- so fires no statement trigger on predictions_log.
CREATE FUNCTION metric_store_escalated(item uuid, counted_source text) RETURNS void
    LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM predictions_log p
                WHERE p.item_id = item AND p.escalated IS NULL) THEN
        UPDATE predictions_log p
           SET escalated = metric_escalated(counted_source, p.tier)
         WHERE p.item_id = item AND p.escalated IS NULL;
    END IF;
END $$;

CREATE FUNCTION predictions_log_escalated() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.escalated := metric_escalated(
        (SELECT i.final_source FROM invoice_items i WHERE i.id = NEW.item_id), NEW.tier);
    RETURN NEW;
END $$;

CREATE TRIGGER predictions_log_escalated
    BEFORE INSERT ON predictions_log
    FOR EACH ROW EXECUTE FUNCTION predictions_log_escalated();

-- The bin spells CONFIDENCE_BINS (10) and the abstention ABSTAINED; the rollup
-- tests compare against a query built from the Python constants. GREATEST
-- skips a NULL, so without the CASE a row with no confidence lands in bin 0.
CREATE FUNCTION metric_prediction_keys(p predictions_log, escalated boolean)
    RETURNS TABLE (metric text, hour timestamptz, key text[], top double precision)
    LANGUAGE sql STABLE PARALLEL SAFE
    AS $$
        SELECT 'predictions', date_trunc('hour', p.produced_at, 'UTC'),
               ARRAY[p.tier,
                     CASE WHEN t.top IS NOT NULL
                          THEN LEAST(GREATEST(floor(t.top * 10)::int, 0), 9)::text END,
                     metric_prediction_keys.escalated::text],
               t.top
          FROM (SELECT max((e->>'confidence')::float8) AS top
                  FROM jsonb_array_elements(p.predictions) AS e
                 WHERE e->>'category' <> '__abstained__') AS t
    $$;

CREATE FUNCTION metric_item_deltas() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        INSERT INTO metric_deltas (metric, hour, key, items, last_seen)
        SELECT k.metric, k.hour, k.key, count(*), max(k.seen)
          FROM new_rows n CROSS JOIN LATERAL metric_item_keys(n) AS k
         GROUP BY 1, 2, 3;
    ELSE
        INSERT INTO metric_deltas (metric, hour, key, items)
        SELECT k.metric, k.hour, k.key, -count(*)
          FROM old_rows o CROSS JOIN LATERAL metric_item_keys(o) AS k
         GROUP BY 1, 2, 3;
    END IF;
    RETURN NULL;
END $$;

-- An update is counted per row, and only when the WHEN clause on its trigger
-- sees a column metric_item_keys reads change: an export stamping exported_at
-- on 5,000 rows then costs a comparison in C per row and no function call,
-- where a statement trigger copied all 5,000 rows twice into transition tables
-- to find that no key moved (export ran 10% slower). Transition tables cannot
-- be narrowed by an UPDATE OF column list. The row's old keys are taken away
-- and its new ones added, and a key that did not move writes nothing; a
-- versions key that did not move still writes when finalized_at rose.
-- test_every_column_a_key_reads_is_in_the_update_trigger_s_when holds the WHEN
-- list to the columns metric_item_keys reads. A final_source that moves first
-- stores any NULL escalated of the item's predictions from the final_source
-- they were counted under, before the backfill command could read the new one.
CREATE FUNCTION metric_item_row_deltas() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.final_source IS DISTINCT FROM NEW.final_source THEN
        PERFORM metric_store_escalated(OLD.id, OLD.final_source);
    END IF;
    INSERT INTO metric_deltas (metric, hour, key, items, last_seen)
    SELECT c.metric, c.hour, c.key, sum(c.sign), max(c.seen) FILTER (WHERE c.sign > 0)
      FROM (SELECT -1 AS sign, k.* FROM metric_item_keys(OLD) AS k
            UNION ALL
            SELECT 1, k.* FROM metric_item_keys(NEW) AS k) AS c
     GROUP BY 1, 2, 3
    HAVING sum(c.sign) <> 0
        OR max(c.seen) FILTER (WHERE c.sign > 0) > max(c.seen) FILTER (WHERE c.sign < 0);
    RETURN NULL;
END $$;

-- A row whose escalated was NULL was counted under the value now stored in it,
-- so storing it moves no key: the old side takes the new value.
CREATE FUNCTION metric_prediction_deltas() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        INSERT INTO metric_deltas (metric, hour, key, items, total)
        SELECT k.metric, k.hour, k.key, count(*), COALESCE(sum(k.top), 0)
          FROM new_rows n CROSS JOIN LATERAL metric_prediction_keys(n, n.escalated) AS k
         GROUP BY 1, 2, 3;
    ELSIF TG_OP = 'DELETE' THEN
        INSERT INTO metric_deltas (metric, hour, key, items, total)
        SELECT k.metric, k.hour, k.key, -count(*), -COALESCE(sum(k.top), 0)
          FROM old_rows o CROSS JOIN LATERAL metric_prediction_keys(o, o.escalated) AS k
         GROUP BY 1, 2, 3;
    ELSE
        INSERT INTO metric_deltas (metric, hour, key, items, total)
        SELECT c.metric, c.hour, c.key, sum(c.sign), COALESCE(sum(c.sign * c.top), 0)
          FROM (SELECT -1 AS sign, k.* FROM old_rows o JOIN new_rows n ON n.id = o.id
                 CROSS JOIN LATERAL metric_prediction_keys(o, COALESCE(o.escalated, n.escalated)) AS k
                UNION ALL
                SELECT 1, k.* FROM new_rows n
                 CROSS JOIN LATERAL metric_prediction_keys(n, n.escalated) AS k) AS c
         GROUP BY 1, 2, 3
        HAVING sum(c.sign) <> 0;
    END IF;
    RETURN NULL;
END $$;

CREATE TRIGGER invoice_items_metrics_insert
    AFTER INSERT ON invoice_items REFERENCING NEW TABLE AS new_rows
    FOR EACH STATEMENT EXECUTE FUNCTION metric_item_deltas();
CREATE TRIGGER invoice_items_metrics_update
    AFTER UPDATE ON invoice_items
    FOR EACH ROW
    WHEN (OLD.arrived_at IS DISTINCT FROM NEW.arrived_at
          OR metric_state(OLD.state) IS DISTINCT FROM metric_state(NEW.state)
          OR OLD.final_source IS DISTINCT FROM NEW.final_source
          OR OLD.threshold_band_id IS DISTINCT FROM NEW.threshold_band_id
          OR OLD.finalized_at IS DISTINCT FROM NEW.finalized_at
          OR OLD.final_category IS DISTINCT FROM NEW.final_category
          OR OLD.reviewed_category IS DISTINCT FROM NEW.reviewed_category
          OR OLD.tier1_model_version IS DISTINCT FROM NEW.tier1_model_version
          OR OLD.tier2_model_version IS DISTINCT FROM NEW.tier2_model_version
          OR OLD.tier3_model_version IS DISTINCT FROM NEW.tier3_model_version
          OR OLD.intake_rules_version IS DISTINCT FROM NEW.intake_rules_version)
    EXECUTE FUNCTION metric_item_row_deltas();
CREATE TRIGGER invoice_items_metrics_delete
    AFTER DELETE ON invoice_items REFERENCING OLD TABLE AS old_rows
    FOR EACH STATEMENT EXECUTE FUNCTION metric_item_deltas();

-- A deleted item's predictions go by the foreign key's cascade, which runs
-- from an AFTER trigger once the item row is gone, too late to read the
-- final_source a NULL escalated was counted under. A BEFORE row trigger still
-- has it, and stores those rows first, so predictions_log's DELETE trigger
-- takes back exactly the keys that were counted, whichever image deletes.
CREATE FUNCTION metric_item_deleting() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM metric_store_escalated(OLD.id, OLD.final_source);
    RETURN OLD;
END $$;

CREATE TRIGGER invoice_items_metrics_deleting
    BEFORE DELETE ON invoice_items
    FOR EACH ROW EXECUTE FUNCTION metric_item_deleting();

CREATE TRIGGER predictions_log_metrics_insert
    AFTER INSERT ON predictions_log REFERENCING NEW TABLE AS new_rows
    FOR EACH STATEMENT EXECUTE FUNCTION metric_prediction_deltas();
CREATE TRIGGER predictions_log_metrics_update
    AFTER UPDATE ON predictions_log REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows
    FOR EACH STATEMENT EXECUTE FUNCTION metric_prediction_deltas();
CREATE TRIGGER predictions_log_metrics_delete
    AFTER DELETE ON predictions_log REFERENCING OLD TABLE AS old_rows
    FOR EACH STATEMENT EXECUTE FUNCTION metric_prediction_deltas();

-- A TRUNCATE fires no row or statement trigger that could take its rows'
-- counts back, so it takes back its table's metrics whole. A TRUNCATE of
-- invoice_items has to cascade to predictions_log, which fires both.
CREATE FUNCTION metric_truncated() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM metric_deltas WHERE metric = ANY(TG_ARGV);
    DELETE FROM metric_rollup WHERE metric = ANY(TG_ARGV);
    RETURN NULL;
END $$;

CREATE TRIGGER invoice_items_metrics_truncate
    AFTER TRUNCATE ON invoice_items
    FOR EACH STATEMENT EXECUTE FUNCTION metric_truncated('items', 'finalized', 'versions');
CREATE TRIGGER predictions_log_metrics_truncate
    AFTER TRUNCATE ON predictions_log
    FOR EACH STATEMENT EXECUTE FUNCTION metric_truncated('predictions');

-- The backfill. The locks at the top hold both tables still until this
-- migration commits, so these counts are exactly the rows the triggers above
-- will never see.
INSERT INTO metric_rollup (metric, hour, key, items, last_seen)
SELECT k.metric, metric_bucket(k.hour), k.key, count(*), max(k.seen)
  FROM invoice_items i CROSS JOIN LATERAL metric_item_keys(i) AS k
 GROUP BY 1, 2, 3;

INSERT INTO metric_rollup (metric, hour, key, items, total)
SELECT k.metric, metric_bucket(k.hour), k.key, count(*), COALESCE(sum(k.top), 0)
  FROM predictions_log p
  LEFT JOIN invoice_items i ON i.id = p.item_id
 CROSS JOIN LATERAL metric_prediction_keys(p, metric_escalated(i.final_source, p.tier)) AS k
 GROUP BY 1, 2, 3;
