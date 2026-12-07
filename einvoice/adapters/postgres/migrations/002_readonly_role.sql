-- A role for readers that must not change anything: the operational dashboard
-- ships without authentication, so the reach of a page someone can open is
-- bounded here instead.
--
-- NOLOGIN: the role grants no way in by itself. An operator attaches a login
-- role to it, which keeps credential handling with whoever owns the deployment.
--
-- Roles are cluster-wide while migrations are per-database, so this creates the
-- role only if some other database in the cluster has not already.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'einvoice_readonly') THEN
        CREATE ROLE einvoice_readonly NOLOGIN;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO einvoice_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO einvoice_readonly;

-- Covers only the tables that exist right now, so a table a later migration
-- adds needs this: an unreadable table makes a dashboard panel return nothing
-- rather than fail. Default privileges are recorded per granting role, so a
-- later migration must be run by the same role that runs this one.
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO einvoice_readonly;
