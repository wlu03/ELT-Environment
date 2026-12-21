import json
import os
from pathlib import Path

from elt_taskgen.destinations import SOURCE_CONNECTOR_CONTRACTS
from elt_taskgen.runtime.airbyte import access_token_provider, definition_versions

from elt_environment.airbyte_runtime import ReplayAirbyteClient
from elt_environment.grader_worker import current_worker


def versions(pin=False, worker=None):
    worker = worker or current_worker()
    url = worker.api if worker else os.environ["AIRBYTE_HARNESS_URL"]
    c = json.loads(
        (
            worker.credentials
            if worker
            else Path(os.environ["ELT_PILOT_TASKGEN"]) / "secrets/airbyte-base.json"
        ).read_text()
    )
    api = ReplayAirbyteClient(
        url,
        token_provider=access_token_provider(url, c["client_id"], c["client_secret"]),
        timeout=240,
    )
    ws = api.list_workspaces()[0]["workspaceId"]
    defs = definition_versions(api.list_source_definitions(ws))
    if pin:
        if worker:
            worker.check_node()
        elif url != "http://localhost:8000/api/public/v1/":
            raise ValueError("Refusing to pin an unknown Airbyte deployment")
        for k, v in SOURCE_CONNECTOR_CONTRACTS.items():
            if k == "flat_files" or defs.get(v.definition_id) == v.connector_version:
                continue
            print("Pinning", k, v.connector_version, flush=True)
            api.request(
                "POST",
                "../../v1/source_definitions/update",
                {
                    "workspaceId": ws,
                    "sourceDefinitionId": v.definition_id,
                    "dockerImageTag": v.connector_version,
                },
            )
        defs = definition_versions(api.list_source_definitions(ws))
    return {
        k: {"required": v.connector_version, "installed": defs.get(v.definition_id)}
        for k, v in SOURCE_CONNECTOR_CONTRACTS.items()
        if k != "flat_files"
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(versions("--pin" in sys.argv), indent=2))
