#!/bin/bash
set -euo pipefail
node=${1:-airbyte-abctl-control-plane}
[[ $node = airbyte-abctl-control-plane || $node =~ ^elt-grader-0[1-6]-control-plane$ ]] || exit 2
# Register the existing benchmark YAML version only in the isolated pilot installation.
digest=sha256:8fd974de2be41d6acad43a3d43576f9940a04c4f289164a2b1a5846d6f676b65
if [[ $node = airbyte-abctl-control-plane ]]; then
    actual=$(docker buildx imagetools inspect airbyte/source-declarative-manifest:6.33.4 |awk '/^Digest:/ {print $2}')
else
    actual=$(docker exec "$node" ctr -n k8s.io images ls |awk '$1=="docker.io/airbyte/source-declarative-manifest:6.33.4" {print $3}')
fi
test "$actual" = "$digest"
docker exec -i "$node" kubectl exec -i -n airbyte-abctl airbyte-db-0 -- sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -v ON_ERROR_STOP=1' <<SQL
INSERT INTO declarative_manifest_image_version (major_version,image_version,image_sha,created_at,updated_at)
VALUES (6,'6.33.4','$digest',now(),now()) ON CONFLICT DO NOTHING;
SQL
