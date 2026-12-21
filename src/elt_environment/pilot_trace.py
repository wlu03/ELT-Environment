"""One private trace directory per attempt. No imports from the agent SDKs."""

from __future__ import annotations

import dataclasses
import datetime as dt
import fcntl
import json
import os
import re
import uuid
from pathlib import Path

KEY = re.compile(
    r"(?i)^(?:authorization|cookie|set-cookie|x-api-key|(?:.*[_-])?(?:password|api[_-]?key|client_secret|private_key|access_token|auth_token|refresh_token|secret_access_key))$"
)
SECRET = re.compile(r"""(?ix)
 (\b(?:bearer|basic)\s+|(?:\b[\w.-]{0,48}(?:password|api[_-]?key|client_secret|access_token|secret_access_key|auth_token))["']?\s*[:=]\s*["']?)[^\s"'<>,;]+
 |\b(?:sk-|tml-)[\w.-]{16,}
 |(?<=://)[^\s/:@]+:[^\s/@]+(?=@)
""")
secrets = set()
turn = 0
request_id = None


def enabled():
    return bool(os.getenv("ELT_PILOT_TRACE"))


def redact(x):
    if isinstance(x, dict):
        return {str(k): "[REDACTED]" if KEY.fullmatch(str(k)) else redact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [redact(v) for v in x]
    if hasattr(x, "model_dump"):
        return redact(x.model_dump(mode="json"))
    if dataclasses.is_dataclass(x):
        return redact(dataclasses.asdict(x))
    if isinstance(x, str):
        for secret in secrets:
            if secret and len(secret) >= 8:
                x = x.replace(secret, "[REDACTED]")
        return SECRET.sub(lambda m: (m[1] or "") + "[REDACTED]", x)
    if isinstance(x, (int, float, bool)) or x is None:
        return x
    return redact(str(x))


def emit(stream, **data):
    if not enabled():
        return
    folder = Path(os.environ["ELT_PILOT_TRACE"])
    obj = dict(
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        turn=turn or None,
        request_id=request_id,
        event_id=uuid.uuid4().hex,
    )
    obj.update(data)
    try:
        raw = json.dumps(redact(obj), ensure_ascii=False, allow_nan=False) + "\n"
        with (folder / (stream + ".jsonl")).open("a", encoding="utf8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(raw)
            f.flush()
    except Exception:
        (folder / "logging_failure").touch()
        raise


def begin(body, protocol, count_only, token):
    global turn, request_id
    if not enabled():
        return
    secrets.add(token)
    if count_only:
        emit("context_events", kind="count_tokens", body=body)
        return
    turn += 1
    request_id = uuid.uuid4().hex
    emit("model_requests", protocol=protocol, body=body)


def before(messages, budget):
    if not enabled() or budget is None:
        return
    inspect_history(messages)
    emit("messages", stage="before_shared", messages=messages)
    for i, m in enumerate(messages):
        if m.get("role") == "tool":
            emit(
                "tool_outputs",
                stage="before_shared",
                index=i,
                tool_call_id=m.get("tool_call_id"),
                output=m.get("content"),
            )


def finish(messages, selected, budget, original, final, attempts):
    if not enabled() or budget is None:
        return
    latest = next(
        (i for i in reversed(range(len(messages))) if messages[i].get("tool_calls")),
        len(messages) - 1,
    )
    affected = []
    for i, (a, b) in enumerate(zip(messages, selected, strict=True)):
        if a != b:
            affected.append(
                dict(
                    index=i,
                    tool_call_id=a.get("tool_call_id"),
                    age="older" if i <= latest else "recent",
                    original_chars=len(a["content"]),
                    retained_chars=len(b["content"]),
                )
            )
    if original > budget:
        emit(
            "context_events",
            kind="shared_budget",
            attempts=attempts,
            affected=affected,
            resolved=final <= budget,
            before=original,
            after=final,
            budget=budget,
        )
    emit("messages", stage="after_shared", messages=selected)
    for i, m in enumerate(selected):
        if m.get("role") == "tool":
            emit(
                "tool_outputs",
                stage="presented",
                index=i,
                tool_call_id=m.get("tool_call_id"),
                output=m.get("content"),
            )
    emit(
        "context_metrics",
        context_window=65536,
        generation_reserve=10240,
        budget=budget,
        before=original,
        after=final,
        removed=original - final,
        modified=len(affected),
        utilization_pct=100 * final / budget,
        over_budget=final > budget,
        provenance="measured",
        full_history=None,
        before_native=None,
    )
    emit("trajectory", stage="rendered", length=final, over_budget=final > budget)


def response(message, finish_reason):
    if not enabled():
        return
    emit("trajectory", stage="parsed", message=message, finish_reason=finish_reason)
    fields = {
        k: message[k]
        for k in ("reasoning_content", "reasoning", "thinking", "thought", "reasoning_summary")
        if message.get(k)
    }
    content = message.get("content")
    if isinstance(content, str):
        thought = re.search(r"(?s)Thought:(.*?)(?=Action:|$)", content)
        if thought:
            fields["explicit_thought"] = thought[1]
    elif isinstance(content, list):
        for i, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in (
                "thinking",
                "reasoning",
                "reasoning_summary",
            ):
                fields[str(i)] = part
    emit(
        "reasoning",
        status="exposed" if fields else "unavailable",
        fields=fields,
        assistant_content=content,
        reasoning_tokens=None,
    )
    for call in message.get("tool_calls") or []:
        emit("tool_calls", call=call)


def summary_marker(messages):
    """Return the recognized framework request, ignoring ordinary tool responses."""
    known = (
        "create a context checkpoint summary",
        "you are a context summarization assistant",
        "you are performing a context checkpoint compaction",
        "you are a conversation summarizer",
        "this session is being continued from a previous conversation that ran out of context",
        "you are an agent specialized in summarizing conversations",
        "you are a helpful ai assistant tasked with summarizing conversations",
    )
    for m in messages:
        if m.get("role") in ("system", "user", "developer"):
            text = str(m.get("content", "")).lower()
            for phrase in known:
                if phrase in text:
                    return phrase
    return None


def inspect_history(messages):
    """Detect explicit framework prompts separately from signs of missing history."""
    global last_tools
    if not enabled():
        return
    phrase = summary_marker(messages)
    if phrase:
        emit("context_events", kind="summarization", evidence=phrase)
        return
    occurrences = {}
    tools = {}
    for item in messages:
        if item.get("role") != "tool" or not item.get("tool_call_id"):
            continue
        key = item["tool_call_id"]
        occurrences[key] = occurrences.get(key, 0) + 1
        if occurrences[key] > 1:
            key = f"{key}#{occurrences[key]}"
        tools[key] = len(str(item.get("content", "")))
    missing = set(last_tools) - tools.keys()
    changed = {
        k: {"before_chars": last_tools[k], "after_chars": tools[k]}
        for k in tools.keys() & last_tools.keys()
        if tools[k] != last_tools[k]
    }
    if missing or changed:
        emit(
            "context_events",
            kind="history_delta",
            missing=sorted(missing),
            modified=changed,
            provenance="observed difference between bridge requests, cause unverified",
        )
    last_tools = tools


last_tools = {}
