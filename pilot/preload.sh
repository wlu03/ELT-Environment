#!/bin/bash
set -eu
node=airbyte-abctl-control-plane
ctr() { docker exec "$node" ctr -n k8s.io images "$@"; }
for image in source-mongodb-v2:1.5.19 source-postgres:3.8.5 source-s3:4.15.20;do
    ctr pull --platform linux/amd64 "docker.io/airbyte/$image"
    if [[ $image == source-mongodb-v2* ]]; then
        ctr tag "docker.io/airbyte/$image" docker.io/airbyte/source-mongodb:1.5.19
    fi
done
