FROM airbyte/source-postgres:3.8.5

# The CDK's row-size estimate can allow several million JDBC tuples in one batch.
ENV AIRBYTE_CONNECTOR_EXTRACT_JDBC_MAX_FETCH_SIZE=65536
