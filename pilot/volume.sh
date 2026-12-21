#!/bin/bash
set -eu
kube() { docker exec -i airbyte-abctl-control-plane kubectl -n airbyte-abctl "$@"; }
mkdir -p -m 711 "$HOME/.airbyte/abctl/data/elt-environment-duckdb"
kube apply -f - <pilot/local-volume.yaml
kube patch cm airbyte-abctl-airbyte-env --type merge -p '{"data":{"JOB_KUBE_LOCAL_VOLUME_ENABLED":"true"}}'
for service in workload-launcher worker server; do
 kube rollout restart "deployment/airbyte-abctl-$service"
done
for service in workload-launcher worker server; do
 kube rollout status "deployment/airbyte-abctl-$service" --timeout=240s
done
