-- Names the landing table for what it holds, invoice lines, rather than for one
-- tax authority's document type. A rename keeps every row, grant, index and the
-- notify trigger's binding; only the names the earlier migrations gave change.
ALTER TABLE ecf_landing RENAME TO invoice_landing;
ALTER SEQUENCE ecf_landing_landing_id_seq RENAME TO invoice_landing_landing_id_seq;
ALTER INDEX ecf_landing_pkey RENAME TO invoice_landing_pkey;
ALTER TRIGGER ecf_landing_notify ON invoice_landing RENAME TO invoice_landing_notify;
