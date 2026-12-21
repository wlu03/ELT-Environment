"""Keep control and treatment attempts on the same clean warehouse setup."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from elt_environment.agent_worker import (
    DUCKDB_AGENTS,
    MINIMAX_CODE_IMAGE,
    SHORTLIST_AGENTS,
    SHORTLIST_IMAGE,
    run_sdk,
)
from elt_environment.runner import AGENTS, AgentConfig, AgentSession, agent_image


class HarnessStudyIsolationTests(unittest.IsolatedAsyncioTestCase):
    def test_fixed_arm_registers_legacy_and_additional_harnesses(self):
        legacy = ("spider", "swe", "openhands", "codex", "claude")
        new = ("pi", "mini-swe", "opencode", "codex-cli", "deep-agents", "minimax-code")
        self.assertEqual(AGENTS, legacy + new)
        self.assertEqual(SHORTLIST_AGENTS, new)
        self.assertCountEqual(DUCKDB_AGENTS, AGENTS)

    def test_minimax_code_uses_its_own_image(self):
        self.assertEqual(agent_image(AgentConfig(agent="minimax-code"), "duckdb"), MINIMAX_CODE_IMAGE)
        self.assertEqual(agent_image(AgentConfig(agent="pi"), "duckdb"), SHORTLIST_IMAGE)

    def test_submission_metrics_fail_closed_on_text_status_or_missing_receipt(self):
        for agent in ("openhands", "codex", "codex-cli"):
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as tmp:
                session = AgentSession(SimpleNamespace(), Mock(), AgentConfig(agent=agent))
                session.root = Path(tmp)
                receipt = session.root / "result.json"
                self.assertEqual(session.solver_metrics(), {"solver_exit_status/incomplete": 1.0})
                receipt.write_text(json.dumps({"finished": True, "exit_status": "completed"}))
                self.assertEqual(session.solver_metrics(), {"solver_exit_status/incomplete": 1.0})
                receipt.write_text(json.dumps({"finished": True, "exit_status": "submitted", "continuations": 2}))
                self.assertEqual(session.solver_metrics(), {
                    "solver_exit_status/submitted": 1.0, "submission_continuations": 2.0,
                })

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
