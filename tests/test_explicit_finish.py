"""Each harness gets a non-terminal, sampled planning step and one explicit submission."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from elt_environment import explicit_finish as policy
from elt_environment.bridge import Pending
from elt_environment.env import EltEnv
from elt_environment.outcomes import ValidReward
from elt_environment.protocol import Request, call
from elt_environment.runner import AgentConfig, AgentSession, AGENTS

NAMES={"codex":"submit", "openhands":"finish", "swe":"submit",
       "codex-cli":"exec_command", "mini-swe":"bash"}
ARGS={"codex-cli":{"cmd":"/tmp/elt-submit"},
      "mini-swe":{"command":"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}}


def configured(a, budget=100):
    session=Mock()
    session.next_request=AsyncMock(return_value=None)
    session.stop_worker=AsyncMock()
    session.solver_metrics.return_value={}
    session.native_submitted.return_value=True
    session.artifact.return_value={"elt/main.tf":"terraform {}"}
    session.duckdb_replay_receipt.return_value={}
    renderer=Mock()
    renderer.get_stop_sequences.return_value=[2]
    renderer.create_conversation_prefix_with_tools.side_effect=lambda tools,prefix:[{"role":"system","content":prefix}]
    renderer.build_generation_prompt.return_value=SimpleNamespace(length=112)
    with patch.dict('os.environ',ELT_PILOT_EXPLICIT_FINISH='1'):
        env=EltEnv(SimpleNamespace(destination="duckdb"),renderer,Mock(),1,
                   AgentConfig(agent=a,max_turns=budget),session_factory=lambda *_:session)
    proto='messages' if a=='claude' else 'responses' if a in ('codex','codex-cli','openhands') else 'chat'
    request=Request(proto,{},[{"role":"user","content":"Build the pipeline."}],[],set())
    env.pending=Pending(policy.prepare(a,request),SimpleNamespace(length=10),
                        asyncio.get_running_loop().create_future())
    return env


async def step(env,text="",calls=None):
    message={"role":"assistant","content":text}
    if calls:message["tool_calls"]=calls
    env.renderer.parse_response.return_value=(message,SimpleNamespace(is_clean=True))
    return await env.step([1,2],extra={"stop_reason":"stop"})


@pytest.mark.parametrize("a",sorted(AGENTS))
def test_planning_and_submission(a):
    async def run():
        env=configured(a)
        wait=env.pending.reply
        req=env.pending.request
        assert bool(req.tools)==(a in policy.ADDED)
        with patch('elt_environment.env.run_grader',new_callable=AsyncMock,return_value=ValidReward(.75)) as grader:
            for text in ["I should inspect the tables.", "I am done.", [
                    {"type":"thinking","thinking":"field removed by renderer"},
                    {"type":"text","text":"Plan a check."}]]:
                result=await step(env,text)
                assert not result.episode_done and not wait.done()
                assert result.metrics["planning_turn"]==1
                env.session.stop_worker.assert_not_awaited()
                grader.assert_not_awaited()
            assert "Plan a check." in str(env.pending.request.messages)
            assert "field removed by renderer" not in str(env.pending.request.messages)
            assert env.turns==3 and env.format_retries==0
            if a=='spider':
                result=await step(env,'Thought: complete.\nAction: Terminate(output="done")')
            else:
                result=await step(env,calls=[call(NAMES.get(a,'submit'),ARGS.get(a,{"message":"complete"}))])
            assert result.episode_done and result.reward==.75
            assert result.metrics["explicit_submission"]==1
            assert result.metrics["agent_budget_exhausted"]==0
            assert result.metrics["planning_turns"]==3
            assert env.turns==4
            grader.assert_awaited_once()
            if a in policy.NATIVE:
                assert wait.done()
                env.session.next_request.assert_awaited_once()
            else:
                assert not wait.done()
                env.session.next_request.assert_not_awaited()
    asyncio.run(run())


@pytest.mark.parametrize("overflow",[False,True])
def test_no_action_budget(overflow):
    async def run():
        env=configured("claude",100 if overflow else 1)
        if overflow:
            env.renderer.build_generation_prompt.return_value=SimpleNamespace(length=60000)
        with patch('elt_environment.env.run_grader',new_callable=AsyncMock,return_value=ValidReward(.0)):
            result=await step(env,[{"type":"thinking","thinking":"unavailable for the next request"}])
            assert result.episode_done and result.metrics['agent_budget_exhausted']==1
            assert result.metrics["explicit_submission"]==0
            assert env.turns==1
            assert not env.pending.reply.done()
    asyncio.run(run())


def test_cli_requires_the_correct_receipt():
    reply={"output":[{"type":"function_call","name":"exec_command","call_id":"c"}]}
    msg={"role":"tool","tool_call_id":"other","content":"Chunk ID: ac\nWall time: 0.001 seconds\nProcess exited with code 0\nOriginal token count: 9\nOutput:\nSubmission recorded."}
    pending=SimpleNamespace(request=SimpleNamespace(messages=[msg]))
    assert not policy.cli_confirmed(reply,pending)
    msg["tool_call_id"]="c"
    assert policy.cli_confirmed(reply,pending)
    msg["content"]=msg["content"].replace("code 0","code 1")+"\nProcess exited with code 0"
    assert not policy.cli_confirmed(reply,pending)
    assert policy.decision('codex-cli',[call('exec_command',{'cmd':'echo /tmp/elt-submit'})],'')=='dispatch'


def test_no_false_positive():
    assert set(AGENTS)==set(policy.NATIVE)|policy.ADDED
    for a in policy.ADDED:
        assert policy.decision(a,[call('submit',{}),call('bash',{})],'')=='invalid'
        assert policy.decision(a,[call('submit',{'message':23})],'')=='invalid'
        assert policy.decision(a,[call('submit',{})],'')=='submit'
        assert policy.decision(a,[call('bash',{'command':'echo submit'})],'')=='dispatch'
    assert policy.decision('spider',[],'I might use Terminate(output="done") later.')=='continue'
    assert policy.decision('spider',[],'Thought: plan\nAction: Bash(code="pwd")')=='dispatch'


@pytest.mark.parametrize('a',sorted(policy.NATIVE))
def test_real_native_receipt_matching(a):
    s=AgentSession.__new__(AgentSession)
    s.config=SimpleNamespace(agent=a)
    rec={"finished":False,"exit_status":"incomplete"}
    s._worker_result=lambda:rec
    assert not s.native_submitted()
    rec.update(finished=True,exit_status="Submitted" if a=="mini-swe" else "submitted")
    assert s.native_submitted()


def test_native_cli_ends_after_command_result_without_an_extra_sample():
    async def run():
        env=configured('codex-cli')
        wait=env.pending.reply
        async def receive():
            actual=wait.result()['output'][0]
            return Pending(Request("responses",{},[{
               "role":"tool","tool_call_id":actual["call_id"],
               "content":"Chunk ID: ac\nWall time: 0.0000 seconds\nProcess exited with code 0\nOriginal token count: 9\nOutput:\nSubmission recorded."
            }],[],set()),SimpleNamespace(length=100),asyncio.get_running_loop().create_future())
        env.session.next_request.side_effect=receive
        with patch('elt_environment.env.run_grader',new_callable=AsyncMock,return_value=ValidReward(1.0)):
            result=await step(env,calls=[call('exec_command',{'cmd':'/tmp/elt-submit'})])
            assert result.episode_done and result.metrics['explicit_submission']==1
            assert env.turns==1 and not env.pending.reply.done()
    asyncio.run(run())


def test_ordinary_call_resumes_after_planning():
    async def run():
        env=configured('pi')
        wait=env.pending.reply
        follow=Pending(Request('chat',{},[],[],set()),SimpleNamespace(length=100),
                       asyncio.get_running_loop().create_future())
        env.session.next_request.return_value=follow
        await step(env,'Check the schema.')
        result=await step(env,calls=[call('bash',{'command':'ls'})])
        assert not result.episode_done and env.turns==2
        assert wait.result()['choices'][0]['message']['tool_calls'][0]['function']['name']=='bash'
        assert env.pending==follow and not follow.reply.done()
        env.session.stop_worker.assert_not_awaited()
    asyncio.run(run())


def test_no_reinjection_of_thinking_or_mutation_of_provider_prompt():
    original=Request('chat',{},[{"role":"system","content":"original"}],[],set())
    new=policy.prepare('pi',original)
    assert len(new.messages)==len(original.messages)==1
    assert original.messages[0]['content']=='original' and not original.tools
    assert len(new.tools)==1
    assert len(policy.continuation(new,'').messages)==2
