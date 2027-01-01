"""A solver removal failure must not leave a running model relay."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from elt_environment.runner import AgentFault, AgentSession


class CleanupTests(IsolatedAsyncioTestCase):
    def session(self):
        return SimpleNamespace(stopped=False, process=None, container_name="solver", model_relay_name="relay")

    async def test_failed_solver_removal_still_removes_relay(self):
        removed = []

        async def docker(*args, **kwargs):
            if args[1] == "rm":
                name = args[-1]
                removed.append(name)
                return SimpleNamespace(returncode=int(name == "solver"), wait=AsyncMock())
            self.assertEqual(args[1:4], ("ps", "-aq", "--filter"))
            return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"still_present", b"")))

        session = self.session()
        with patch("elt_environment.runner.asyncio.create_subprocess_exec", side_effect=docker):
            with self.assertRaisesRegex(AgentFault, "container_cleanup_failed"):
                await AgentSession.stop_worker(session)
        self.assertCountEqual(removed, ["solver", "relay"])
        self.assertFalse(session.stopped)

    async def test_already_removed_containers_are_idempotent(self):
        session = self.session()

        async def docker(*args, **kwargs):
            if args[1] == "rm":
                return SimpleNamespace(returncode=1, wait=AsyncMock())
            return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

        with patch("elt_environment.runner.asyncio.create_subprocess_exec", side_effect=docker) as process:
            await AgentSession.stop_worker(session)
            await AgentSession.stop_worker(session)
        self.assertTrue(session.stopped)
        self.assertEqual(process.call_count, 4)
