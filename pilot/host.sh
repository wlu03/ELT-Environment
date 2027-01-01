#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
export PATH="$PWD/pilot/bin:$PWD/.venv/bin:$PATH"
export DOCKER_CONFIG="$PWD/.state/docker-client"
export AIRBYTE_HARNESS_URL=http://localhost:8000/api/public/v1/
export ELT_PILOT_FILE=local/elt-pilot-file
export ELT_PILOT_TASKGEN="${ELT_PILOT_TASKGEN:-$PWD/.state/study/ELT-taskgen}"
export PYTHONPATH="$PWD/src:$ELT_PILOT_TASKGEN/src"
export ELT_PILOT_MODEL=thinkingmachines/Inkling-2-Mini:peft:65536:free
if [[ -n "${ELT_COMPARISON_EVAL:-}" ]]; then
    deps="$ELT_COMPARISON_EVAL/.state"
    export HF_HOME="$deps/hf" HF_HUB_OFFLINE=1
    export PYTHONPATH="$deps/qwen:$PYTHONPATH:$ELT_COMPARISON_EVAL"
    export ELT_AIRBYTE_REGISTRATION_TIMEOUT_S=420
fi
export ELT_PILOT_BRIDGE="$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')"
test -n "$ELT_PILOT_BRIDGE"
exec "$@"
