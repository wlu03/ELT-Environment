import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import pytest
from elt_environment import pilot_trace as tr
from elt_environment.protocol import Request, call


class Characters:
    def build_generation_prompt(self, messages):
        return SimpleNamespace(length=sum(len(m["content"]) for m in messages), messages=messages)


def rows(folder, name):
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]


@pytest.mark.parametrize("size", [55295, 55296, 55297])
def test_threshold(tmp_path, monkeypatch, size):
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    request = Request("chat", {}, [{"role": "user", "content": "x" * size}], [], set())
    result = request.render(Characters(), max_input_tokens=55296)
    metric = rows(tmp_path, "context_metrics")[0]
    assert metric["over_budget"] == (size > 55296)
    assert metric["removed"] == 0 and result.length == size


def test_original_and_recent(tmp_path, monkeypatch):
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    messages = [{"role": "user", "content": "x"}]
    for i in ("old", "new"):
        messages.extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [call("Read", {}, i)]},
                {"role": "tool", "tool_call_id": i, "content": i * 30000},
            ]
        )
    req = Request("chat", {}, messages, [], set())
    response = req.render(Characters(), max_input_tokens=55296)
    event = rows(tmp_path, "context_events")[0]
    assert [r["age"] for r in event["affected"]] == ["older", "recent"]
    assert event["resolved"] and response.length == event["after"]
    assert rows(tmp_path, "tool_outputs")[0]["output"] == "old" * 30000
    assert messages[-1]["content"] == "new" * 30000


def test_exposed_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    tr.begin({"api_key": "test-key", "content": "Bearer abcTOKEN"}, "chat", False, "opaque-token")
    tr.response(
        {"role": "assistant", "content": "plan opaque-token", "reasoning_content": "visible"},
        "stop",
    )
    tr.response({"role": "assistant", "content": "final"}, "stop")
    data = rows(tmp_path, "reasoning")
    assert data[0]["fields"] == {"reasoning_content": "visible"}
    assert data[1]["status"] == "unavailable"
    for path in tmp_path.iterdir():
        for token in ["test-key", "abcTOKEN", "opaque-token"]:
            assert token not in path.read_text()


def test_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            "from elt_environment import pilot_trace as t; import os; t.emit('trajectory',stage='a'); os._exit(7)",
        ]
    )
    assert p.returncode == 7 and rows(tmp_path, "trajectory")[0]["stage"] == "a"


def test_real_renderer(tmp_path, monkeypatch):
    from elt_environment.env import cached_renderer

    renderer = cached_renderer("thinkingmachines/Inkling-2-Mini:peft:65536:free", "tml_v0")
    messages = [
        dict(role="user", content="print"),
        dict(role="assistant", content="", tool_calls=[call("Read", {}, "t")]),
        dict(role="tool", tool_call_id="t", content="abc def xyz 123\n" * 20000),
    ]
    request = Request("chat", {}, messages, [], set())
    monkeypatch.delenv("ELT_PILOT_TRACE", raising=False)
    original = request.render(renderer, max_input_tokens=55296)
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    final = request.render(renderer, max_input_tokens=55296)
    assert final.to_ints() == original.to_ints()
    metric = rows(tmp_path, "context_metrics")[0]
    assert metric["before"] > 55296 >= metric["after"] == final.length


def test_identify_history_change(tmp_path, monkeypatch):
    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    monkeypatch.setattr(tr, "last_tools", {})
    tr.inspect_history([dict(role="tool", tool_call_id="one", content="test")])
    tr.inspect_history([])
    tr.inspect_history([dict(role="system", content="Create a context checkpoint summary")])
    events = rows(tmp_path, "context_events")
    assert events[0]["missing"] == ["one"]
    assert events[1]["kind"] == "summarization"


def test_live_summary_request_cannot_reach_sampler(tmp_path, monkeypatch):
    import asyncio
    import aiohttp
    from elt_environment.bridge import Bridge

    monkeypatch.setenv("ELT_PILOT_TRACE", str(tmp_path))
    async def check():
        bridge = Bridge(Characters(), max_input_tokens=55296)
        await bridge.start()
        try:
            async with aiohttp.ClientSession(headers={"x-api-key": bridge.token}) as client:
                body = {"model":"fixture", "input":[{"role":"user", "content":
                    "You are performing a context checkpoint compaction. Create a context checkpoint summary."}]}
                async with client.post(f"http://127.0.0.1:{bridge.port}/v1/responses",json=body,
                                       timeout=aiohttp.ClientTimeout(total=3)) as response:
                    assert response.status == 400
            assert bridge.failure.result() == "unexpected_summarization"
            assert bridge.pending.empty()
            assert rows(tmp_path, "trajectory")[-1]["stage"] == "blocked_compaction"
            assert not (tmp_path/"token_usage.jsonl").exists()
        finally:
            await bridge.close()
    asyncio.run(check())
