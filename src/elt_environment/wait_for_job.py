"""Watch a single Airbyte sync in the current development workspace."""

import argparse
import base64
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import yaml


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # The task-scoped Basic credentials belong only to the configured server.
        return None


def job_request(config: dict, job_id: int) -> Request:
    if type(job_id) is not int or job_id < 1:
        raise ValueError("expected the numeric job ID returned by POST jobs")
    base = config["server_url"].rstrip("/")
    url = urlsplit(base)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("invalid Airbyte API base")
    pair = (config["username"] + ":" + config["password"]).encode()
    return Request(
        f"{base}/jobs/{job_id}",
        headers={
            "Authorization": "Basic " + base64.b64encode(pair).decode(),
            "Accept": "application/json",
        },
    )


def wait(config: dict, job_id: int, timeout: int) -> int:
    request = job_request(config, job_id)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    deadline = time.monotonic() + timeout
    status = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with opener.open(request, timeout=min(10, remaining)) as response:
                body = json.load(response)
            job = body.get("data", body.get("job", body))
            if str(job["jobId"]) != str(job_id):
                raise ValueError("job ID mismatch")
            status = job["status"].lower()
            if status == "succeeded":
                print(f"Job {job_id} succeeded.")
                return 0
            if status in {"failed", "cancelled", "canceled"}:
                print(f"Job {job_id} {status}. Inspect the job before retrying.")
                return 1
            if status not in {"pending", "running", "incomplete", "queued", "waiting", "retrying"}:
                raise ValueError("unrecognized job status")
        except HTTPError as error:
            error.close()
            if error.code not in {429, 500, 502, 503, 504}:
                print(f"Job {job_id} returned HTTP {error.code}. Check the job ID and workspace.")
                return 1
        except OSError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            break
        # Reserve a final query even for a short wait. Avoid a busy loop near expiry.
        time.sleep(min(10, remaining - 1))
    label = f"last seen {status}" if status else "status unavailable"
    print(
        f"Job {job_id} has no confirmed result ({label}). Wait again with the same ID. Do not resubmit."
    )
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", type=int, help="jobId returned by the sync request")
    parser.add_argument(
        "--timeout", type=int, default=90, help="maximum wait in seconds (default 90)"
    )
    args = parser.parse_args()
    if args.timeout < 1 or args.job_id < 1:
        parser.error("use a positive job ID and timeout")
    try:
        config = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())["Airbyte"][
            "config"
        ]
        return wait(config, args.job_id, args.timeout)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, yaml.YAMLError):
        # Neither submitted credentials nor untrusted server bodies belong in the transcript.
        print(
            "Could not read the scoped Airbyte config or job status. Check the job before continuing."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
