#!/bin/bash
set -euo pipefail
# Register the existing benchmark YAML version only in the isolated pilot installation.
digest=sha256:8fd974de2be41d6acad43a3d43576f9940a04c4f289164a2b1a5846d6f676b65
test "$(docker buildx imagetools inspect airbyte/source-declarative-manifest:6.33.4 |awk '/^Digest:/ {print $2}')" = "$digest"
docker exec -i airbyte-abctl-control-plane kubectl exec -i -n airbyte-abctl airbyte-db-0 -- sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -v ON_ERROR_STOP=1' <<SQL
INSERT INTO declarative_manifest_image_version (major_version,image_version,image_sha,created_at,updated_at)
VALUES (6,'6.33.4','$digest',now(),now()) ON CONFLICT DO NOTHING;
SQL
