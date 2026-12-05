-- Read access for the FPL Agent app (run once after the first `databricks bundle deploy` creates the app).
-- The app runs as its own service principal; Unity Catalog gives it nothing by default.
-- Replace <app-client-id> with the app's service principal client id:
--   databricks apps get fpl-agent   ->  "service_principal_client_id"
-- Read-only on purpose: the app never writes tables (the private tips bronze table is not granted either).
GRANT USE CATALOG ON CATALOG fpl TO `<app-client-id>`;
GRANT USE SCHEMA, SELECT ON SCHEMA fpl.silver TO `<app-client-id>`;
GRANT USE SCHEMA, SELECT ON SCHEMA fpl.gold TO `<app-client-id>`;
