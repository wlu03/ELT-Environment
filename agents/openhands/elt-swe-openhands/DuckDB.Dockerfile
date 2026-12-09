FROM elt-swe-duckdb AS terraform_mirror
FROM elt-swe-openhands:1.66.0

RUN pip install --no-cache-dir dbt-duckdb==1.10.0 duckdb==1.4.2
COPY --from=terraform_mirror /opt/elt-terraform /opt/elt-terraform
COPY --from=terraform_mirror /usr/local/bin/terraform /usr/local/bin/terraform
COPY model_relay.py /opt/elt/model_relay.py
ENV TF_CLI_CONFIG_FILE=/opt/elt-terraform/terraform.rc CHECKPOINT_DISABLE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
