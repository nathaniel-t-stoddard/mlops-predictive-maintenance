#!/bin/sh
# Creates the database roles once, as the Postgres superuser. Run by the postgres image on first start
# (docker-entrypoint-initdb.d) and by CI before migrations.
#
#   pdm_owner  owns the schema and runs migrations. Not a superuser.
#   pdm_app    the login for the API and workers: reads and writes fleet tables, can only INSERT and SELECT
#              the audit log (a trigger also refuses UPDATE/DELETE for everyone), cannot change the schema.
set -eu
: "${PDM_DB:=pdm}"
: "${PDM_OWNER_PASSWORD:?set PDM_OWNER_PASSWORD}"
: "${PDM_APP_PASSWORD:?set PDM_APP_PASSWORD}"

psql -v ON_ERROR_STOP=1 --username "${POSTGRES_USER:-postgres}" --dbname "${POSTGRES_DB:-postgres}" \
  -v db="$PDM_DB" -v owner_pw="$PDM_OWNER_PASSWORD" -v app_pw="$PDM_APP_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE pdm_owner LOGIN NOSUPERUSER NOCREATEROLE PASSWORD %L', :'owner_pw')
  WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pdm_owner') \gexec
SELECT format('CREATE ROLE pdm_app LOGIN NOSUPERUSER NOCREATEROLE PASSWORD %L', :'app_pw')
  WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pdm_app') \gexec
SELECT format('CREATE DATABASE %I OWNER pdm_owner', :'db')
  WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db') \gexec
\connect :db
REVOKE ALL ON DATABASE :"db" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"db" TO pdm_owner, pdm_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
ALTER SCHEMA public OWNER TO pdm_owner;
SQL
