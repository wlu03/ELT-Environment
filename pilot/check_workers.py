from elt_environment.runner import AGENTS, AgentConfig, preflight
from pathlib import Path

for a in AGENTS:
    worker = (
        Path.cwd()
        / ".state"
        / {"swe": "swe", "openhands": "openhands-1.66.0"}.get(a, "workers")
        / "bin/python"
    )
    try:
        preflight(
            AgentConfig(
                agent=a,
                python=str(worker),
                inputs_root=".state",
                duckdb_control_port=1,
                duckdb_local_root="/tmp",
            ),
            docker=False,
        )
    except Exception as e:
        print(a, type(e).__name__, str(e)[:110], flush=True)
    else:
        print(a, "passed", flush=True)
