"""Opt-in pilot policy. The normal benchmark has no extra tools or prompts."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace

from elt_environment.protocol import Request

# Native terminal actions must still execute inside the original worker.
NATIVE = {
    "swe": "call submit",
    "openhands": "call finish",
    "codex": "call submit",
    "spider": 'use Action: Terminate(output="...")',
    "mini-swe": "run echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT with bash",
    "codex-cli": "run /tmp/elt-submit as the entire exec_command command",
}
ADDED = frozenset({"pi", "claude", "opencode", "minimax-code", "deep-agents"})
SUBMIT = {
    "name": "submit",
    "description": "End this task and submit the current workspace for grading. Call alone after verification or a genuine blocker.",
    "parameters": {
        "type": "object",
        "properties": {"message": {"type": "string", "description": "Brief outcome or blocker."}},
        "additionalProperties": False,
    },
}
# Spider uses a text action language, including multiline actions. Let the native
# parser validate the command and execute it, never infer success from prose.
SPIDER = re.compile(
    r'(?im)^\s*(?:["\']?Action["\']?\s*:\s*)?'
    r'(Bash|Terminate|CreateFile|EditFile|LOCAL_DB_SQL|SNOWFLAKE_EXEC_SQL|SF_GET_TABLES|'
    r'SF_GET_TABLE_INFO|SF_SAMPLE_ROWS)\s*\('
)


def enabled() -> bool:
    return os.getenv("ELT_PILOT_EXPLICIT_FINISH") == "1"


def prepare(agent: str, request: Request) -> Request:
    if agent not in ADDED and agent not in NATIVE:
        raise ValueError(f"Unknown explicit finish policy for {agent}")
    tools = list(request.tools)
    if agent in ADDED:
        if any(t["name"] == "submit" for t in tools):
            raise ValueError("A new native submit action needs review")
        tools.append(SUBMIT)
    instruction = (
        "You may use a turn to plan without invoking a tool. A text reply leaves the task open. "
        "When you are ready to submit the workspace or have reached a genuine blocker, "
        + NATIVE.get(agent, "call submit") + " as a separate action. "
        "Submission ends the task immediately. No subsequent final report is needed."
    )
    messages = list(request.messages)
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        messages[0] = dict(messages[0], content=messages[0]["content"] + "\n\n" + instruction)
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return replace(request, tools=tools, messages=messages)


def continuation(request: Request, visible_text: str) -> Request:
    # Only ordinary visible assistant text is usable. Never read saved traces,
    # pass through thinking blocks or create a synthetic tool output.
    messages = list(request.messages)
    if visible_text.strip():
        messages.append({"role": "assistant", "content": visible_text})
    messages.append({"role": "user", "content":
        "Continue the same task. No action ran on that turn. Use the explicit submission action when ready."})
    return replace(request, messages=messages)


def decision(agent, calls, visible_text):
    """Return continue, dispatch, invalid, submit, or cli_submit."""
    if not calls:
        if agent == "spider" and SPIDER.search(visible_text):
            return "dispatch"
        return "continue"
    if agent in ADDED and any(tc.function.name == "submit" for tc in calls):
        if len(calls) != 1:
            return "invalid"
        try:
            args = json.loads(calls[0].function.arguments)
        except (TypeError, ValueError):
            return "invalid"
        valid = (isinstance(args, dict) and set(args) <= {"message"}
                 and isinstance(args.get("message", ""), str))
        return "submit" if valid else "invalid"
    if agent == "codex-cli" and len(calls) == 1 and calls[0].function.name == "exec_command":
        try:
            args = json.loads(calls[0].function.arguments)
        except (TypeError, ValueError):
            return "invalid"
        if isinstance(args, dict) and isinstance(args.get("cmd"), str) and args["cmd"].strip() == "/tmp/elt-submit":
            return "cli_submit"
    return "dispatch"


def cli_confirmed(reply, pending):
    """Match only the native call's own exit receipt. Ignore success strings in stdout."""
    ids = [x.get("call_id") for x in reply.get("output", [])
           if x.get("type") == "function_call" and x.get("name") == "exec_command"]
    if len(ids) != 1 or not ids[0] or pending is None:
        return False
    for msg in reversed(pending.request.messages):
        if msg.get("role") != "tool" or msg.get("tool_call_id") != ids[0]:
            continue
        header = str(msg.get("content", "")).split("Output:", 1)[0]
        return bool(re.fullmatch(
            r"(?:Chunk ID: [^\n]+\n)?Wall time: [0-9.]+ seconds\nProcess exited with code 0"
            r"(?:\n(?:Original token count|Token count): [0-9]+)?\s*", header))
    return False
