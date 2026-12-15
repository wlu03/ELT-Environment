"""Bound follow-ups within one SDK conversation and one evaluation budget."""

from dataclasses import dataclass


@dataclass
class Submission:
    tool: str
    message: str | None = None
    continuations: int = 0
    consecutive: int = 0

    def follow_up(self, *, progressed: bool) -> str | None:
        if progressed:
            self.consecutive = 0
        if self.consecutive >= 3:
            return None
        self.consecutive += 1
        self.continuations += 1
        return (
            "Your last reply ended without submitting. Continue from the current workspace. "
            "Use a tool now to perform the next unfinished step. If both stages are verified "
            f"or you cannot proceed, call {self.tool} with a brief outcome."
        )

    def result(self, *, error: bool) -> dict:
        submitted = not error and self.message is not None
        status = "submitted" if submitted else "incomplete"
        return {
            "finished": submitted,
            "exit_status": "error" if error else status,
            "continuations": self.continuations,
        }
