"""Create isolated local credentials for the new pilot Airbyte instance only."""

import base64, json, os, subprocess
from pathlib import Path

os.umask(0o077)
p = Path(".state/study/ELT-taskgen/secrets")
p.mkdir(exist_ok=True)
creds = p / "airbyte-base.json"
if not creds.exists():
    data = json.loads(
        subprocess.check_output(
            [
                "docker",
                "exec",
                "airbyte-abctl-control-plane",
                "kubectl",
                "get",
                "secret",
                "airbyte-auth-secrets",
                "-n",
                "airbyte-abctl",
                "-o",
                "json",
            ]
        )
    )["data"]
    with creds.open("x") as f:
        json.dump(
            {
                "client_" + k: base64.b64decode(data["instance-admin-client-" + k]).decode()
                for k in ("id", "secret")
            },
            f,
        )
os.execv(
    ".venv/bin/elt-taskgen",
    [
        "elt-taskgen",
        "runtime",
        "airbyte-gateway",
        "--listen",
        "127.0.0.1:8006",
        "--airbyte-credential",
        str(creds),
        "--gateway-credential",
        str(p / "airbyte-gateway.json"),
        "--create-credential",
        "--quiet",
    ],
)
