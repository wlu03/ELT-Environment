"""Keep control and treatment attempts on the same clean warehouse setup."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from elt_environment.agent_worker import DUCKDB_AGENTS, SHORTLIST_AGENTS, run_sdk
from elt_environment.runner import AGENTS


class HarnessStudyIsolationTests(unittest.IsolatedAsyncioTestCase):
    def test_fixed_arm_registers_five_legacy_and_five_additional_harnesses(self):
        legacy = ("spider", "swe", "openhands", "codex", "claude")
        new = ("pi", "mini-swe", "opencode", "codex-cli", "deep-agents")
        self.assertEqual(AGENTS, legacy + new)
        self.assertEqual(SHORTLIST_AGENTS, new)
        self.assertCountEqual(DUCKDB_AGENTS, AGENTS)

    async def test_reset_failure_blocks_even_a_legacy_runner_that_would_catch_it(self):
        prepare = Mock(side_effect=RuntimeError("fixture reset failed"))
        body = AsyncMock()
        upstream = SimpleNamespace(prepare_destination=prepare, _run_task_body=body)
        spec = {
            "agent": "codex",
            "image": "fixture-image",
            "network": "fixture-network",
            "destination": "snowflake",
            "inputs_root": "/fixture/inputs",
            "task_id": "fixture",
        }
        with patch("elt_environment.agent_worker.load", return_value=upstream):
            with self.assertRaisesRegex(RuntimeError, "fixture reset failed"):
                await run_sdk(spec, Path("/fixture/agents"))
        prepare.assert_called_once_with("snowflake", Path("/fixture/inputs/fixture"), None)
        body.assert_not_called()
