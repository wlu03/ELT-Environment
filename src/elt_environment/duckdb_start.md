# DuckDB workspace reference

The task requirements are in [README.md](README.md) and
`/workspace/data_model.yaml`. Source descriptions are in `/workspace/schemas/`.
Use `/workspace/config.yaml` for the assigned settings. Examples in the
connector references are illustrative. Keep credentials and state private.

Keep the project source in `/workspace/elt`. Use regular UTF-8 files for
Terraform (`.tf`), dbt SQL (`.sql`) and project settings (`.yml` or `.yaml`).
Together these files, including the starter, can total up to 4 MiB across
512 files. Leave the supplied `profiles.yml` unchanged.

## Terraform and Airbyte

Work in `/workspace/elt`. The supplied `main.tf` pins the Airbyte provider.
Keep that declaration intact. You can append your configuration or use
new `.tf` files in the same directory. The installed provider uses
`Airbyte.config.server_url`, `username` and `password`. Use the assigned
`workspace_id`. See `airbyte_Provider.md` in this directory.

Use the sources present in your config. The source definition IDs are in
`Airbyte.config`. The table lists the supported connectors.

| Config section | Definition ID field | Field reference |
| --- | --- | --- |
| `postgres` | `postgres_definition_id` | `source_postgres.md` |
| `mongodb` | `mongodb_definition_id` | `source_mongodb_v2.md` |
| `custom_api` | `custom_api_definition_id` | `source_custom_api.md` |
| `aws_s3` | `s3_definition_id` | `source_s3.md` |
| `flat_files` | `files_definition_id` | `source_file.md` |

Use the [DuckDB destination](destination_duckdb.md) and `connection.md`.
In `configurations.streams` preserve the configured `name` and `sync_mode`.
Use the destination namespace. The custom connector configuration fields
take JSON strings.

Run Terraform in `/workspace/elt`. Keep the applied resources and local
`terraform.tfstate` there. The state contains the `connection_id` of each
`airbyte_connection` instance.

## Syncs and database access

The configured `server_url` includes the API base. Use HTTP Basic
authentication and `POST jobs` with the connection ID as shown in
`trigger_job.md`. Only one process can write the database at a time.
Wait for a successful sync before starting the next one.

`python /workspace/wait_for_job.py JOB_ID` checks a single returned
`jobId` with `GET jobs/<jobId>`. It reads credentials locally. Exit 0
confirms success. Exit 1 indicates an error. Exit 2 means the result is
still unknown. In that case wait again with the same ID. The default
wait is 90 seconds. Use `--timeout 20` for a shorter wait.

Airbyte and the solver use different paths to the same file. Airbyte
uses `duckdb.config.destination_path`. Python's `duckdb` package opens
`/duckdb/warehouse.duckdb`. Close readers before another writer starts.
The connector stores JSON in `_airbyte_data` under
`<schema>._airbyte_raw_<stream>`. The schema is in `duckdb.config.schema`.

## dbt

Keep one project under `/workspace/elt`. The supplied `/workspace/profiles.yml`
defines profile `elt_environment` and output schema `elt_models`. Run
`dbt run --profiles-dir /workspace` from the project directory after
the syncs succeed. If a local package is supplied, see `dbt_utils.md`.
