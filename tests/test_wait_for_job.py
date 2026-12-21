"""A read-only single-job waiter must never replay a sync or report false success."""

from __future__ import annotations

import base64
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from elt_environment import wait_for_job as jobs

CONFIG = {"server_url": "http://elt-egress:7801/api/public/v1/", "username": "solver", "password": "fixture-password"}


def response(status, job=25):
    return io.BytesIO(json.dumps({"jobId": job, "status": status}).encode())


class JobWaitTests(unittest.TestCase):
    def watch(self, responses, timeout=90):
        clock = Mock()
        clock.now = 0
        clock.monotonic.side_effect = lambda: clock.now

        def advance(seconds):
            self.assertGreater(seconds, 0)
            clock.now += seconds

        clock.sleep.side_effect = advance
        opener = Mock()
        opener.open.side_effect = responses
        output = io.StringIO()
        with (patch.object(jobs, "build_opener", return_value=opener), patch.object(jobs, "time", clock),
              redirect_stdout(output)):
            result = jobs.wait(CONFIG, 25, timeout)
        self.assertNotIn(CONFIG["password"], output.getvalue())
        for item in opener.open.call_args_list:
            request = item.args[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.full_url, CONFIG["server_url"] + "jobs/25")
            self.assertIsNone(request.data)
            self.assertEqual(request.get_header("Authorization"), "Basic " + base64.b64encode(b"solver:fixture-password").decode())
            self.assertLessEqual(item.kwargs["timeout"], 10)
        self.assertLessEqual(clock.now, timeout)
        return result, opener.open.call_count, output.getvalue()

    def test_wait_through_running_and_transient_read_failure(self):
        responses = [
            response("pending"), TimeoutError(),
            HTTPError("http://fixture", 503, "maintenance", {}, io.BytesIO(b"fixture-password")),
            response("running"), response("succeeded"),
        ]
        self.assertEqual(self.watch(responses)[:2], (0, 5))

    def test_timeout_never_resubmits(self):
        status, count, output = self.watch([response("running") for _ in range(20)], timeout=21)
        self.assertEqual((status, count), (2, 3))
        self.assertIn("same ID", output)
        self.assertIn("Do not resubmit", output)

    def test_status_is_terminal_only_for_matching_job(self):
        for status in ["failed", "cancelled", "canceled"]:
            self.assertEqual(self.watch([response(status)])[:2], (1, 1))
        with self.assertRaises(ValueError):
            self.watch([response("succeeded", job=26)])
        with self.assertRaises(ValueError):
            self.watch([response("unknown")])
        with self.assertRaises(ValueError):
            self.watch([io.BytesIO(b"garbage")])

    def test_forbidden_job_does_not_retry_or_disclose_response(self):
        forbidden = HTTPError("http://fixture", 403, "scope", {}, io.BytesIO(b"fixture-password"))
        self.assertEqual(self.watch([forbidden])[:2], (1, 1))

    def test_bad_job_ids_and_ambiguous_config_are_rejected(self):
        for job_id in (-1, 0, True, "25/../../workspaces", "26"):
            with self.assertRaises(ValueError):
                jobs.job_request(CONFIG, job_id)
        with self.assertRaises(ValueError):
            jobs.job_request({**CONFIG, "server_url": "http://other@localhost"}, 25)
        self.assertIsNone(jobs.NoRedirect().redirect_request(None))


if __name__ == "__main__":
    unittest.main()
