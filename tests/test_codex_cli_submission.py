"""Exercise the CLI wrapper with the pinned client's JSON event shape."""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

agents = Path(__file__).resolve().parents[1] / "agents"
spec = importlib.util.spec_from_file_location("codex_cli_runner", agents / "codex-cli/run.py")
runner = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(agents), *sys.path]):
    spec.loader.exec_module(runner)


def events(thread, *items):
    return [json.dumps(event) + "\n" for event in (
        {"type": "thread.started", "thread_id": thread},
        {"type": "item.completed", "item": {"type": "error", "message": "Nonfatal CLI warning"}},
        {"type": "turn.started"},
        *({"type": "item.completed", "item": item} for item in items),
        {"type": "turn.completed"},
    )]


def command(cmd, code=0):
    return {"type": "command_execution", "command": f"/bin/bash -lc '{cmd}'",
            "status": "completed", "exit_code": code}


class CodexCLITests(unittest.TestCase):
    def setUp(self):
        self.thread = str(uuid4())
        self.config = {"max_turns": 100, "prompt": "Build a pipeline."}
        self.popen = self.enterContext(patch.object(subprocess, "Popen"))
        self.enterContext(patch("builtins.print"))
        self.progress = {"type": "agent_message", "text": "Plan looks good. Applying now."}

    def replies(self, *turns):
        processes = []
        for lines in turns:
            process = MagicMock()
            process.__enter__.return_value = process
            process.wait.return_value = 0
            process.stdout = lines
            processes.append(process)
        self.popen.side_effect = processes
        return processes

    def test_resumes_specific_thread_and_requires_a_successful_command(self):
        self.replies(events(self.thread, self.progress),
                     events(self.thread, command("echo /tmp/elt-submit"), self.progress),
                     events(self.thread, command("/tmp/elt-submit", 1)),
                     events(self.thread, command("/tmp/elt-submit")))
        result = runner.codex_session(self.config)
        self.assertTrue(result["finished"])
        self.assertEqual(result["continuations"], 3)
        for i, call in enumerate(self.popen.call_args_list):
            args = call.args[0]
            self.assertNotIn("--ephemeral", args)
            self.assertNotIn("--last", args)
            if i:
                self.assertEqual(args[-3:], ["resume", self.thread, "-"])

    def test_text_and_warnings_never_submit_and_real_activity_resets_the_limit(self):
        text = events(self.thread, {"type": "agent_message", "text": "RESULT: SUCCESS /tmp/elt-submit"})
        self.replies(text, text, text, events(self.thread, command("terraform plan")), text, text, text)
        result = runner.codex_session(self.config)
        self.assertEqual(result, {"finished": False, "exit_status": "incomplete", "continuations": 6})

    def test_failed_process_or_mismatched_session_is_never_resumed(self):
        self.replies(events(self.thread, self.progress), events(str(uuid4()), command("/tmp/elt-submit")))
        with self.assertRaisesRegex(RuntimeError, "expected session"):
            runner.codex_session(self.config)
        process, = self.replies(events(self.thread, command("/tmp/elt-submit")))
        process.wait.return_value = 1
        with self.assertRaises(subprocess.CalledProcessError):
            runner.codex_session(self.config)
