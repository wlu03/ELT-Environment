"""Launch the pinned SWE-ReX server with prompt-synchronized PTY writes.

The host passes this file to the DuckDB solver's Python interpreter. Keep
the entry point independent of host packages and of the task workspace.
"""

import hashlib
import inspect
import os
import sys
from functools import wraps

# SWE-ReX 1.4.0 in the DuckDB solver. It spawns Bash with echo disabled,
# resets the prompt, then waits for the prompt before completing start().
START_SHA256 = "03db85161d77f20cbcd8438c40474676fd5e3c3427b227123e192e9984b59251"


def configure_session(session):
    original = session.start
    try:
        code = inspect.getsource(original).encode()
    except (OSError, TypeError):
        return False
    if hashlib.sha256(code).hexdigest() != START_SHA256:
        return False

    @wraps(original)
    async def start(self):
        result = await original(self)
        # Pexpect's default 50 ms delay protects interactive password prompts.
        # The task has a dedicated non-echoing PTY and an explicit ready prompt.
        try:
            echo = self.shell.getecho()
        except (AttributeError, OSError):
            return result
        if echo is False:
            self.shell.delaybeforesend = None
        return result

    session.start = start
    return True


if __name__ == "__main__":
    try:
        from swerex.runtime.local import BashSession
        from swerex.server import main
    except ImportError:
        os.execvp("swerex-remote", ["swerex-remote", *sys.argv[1:]])
    configure_session(BashSession)
    sys.exit(main())
