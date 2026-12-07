-- Wakes the worker when rows land. Statement-level, so a bulk load fires once,
-- and payload-free, because the worker's response to any wake is the same pass
-- and Postgres coalesces identical pending notifications on a channel. Nothing
-- in this repository writes ecf_landing in production, so the trigger is what
-- lets an external loader wake the pipeline without knowing the worker exists.
CREATE FUNCTION notify_landing() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_notify('einvoice_landing', '');
    RETURN NULL;
END $$;

CREATE TRIGGER ecf_landing_notify
    AFTER INSERT ON ecf_landing
    FOR EACH STATEMENT EXECUTE FUNCTION notify_landing();

-- The worker's housekeeping clock asks when a command last finished cleanly,
-- on every start. Partial on a clean exit because that is the only outcome the
-- question counts.
CREATE INDEX idx_command_runs_last_clean
    ON command_runs (command, finished_at DESC)
    WHERE exit_status = 0;
