"""Snapshot preparation evidence. Does not mark an unexecuted harness compliant."""

import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import psutil
from connectors import versions
from run import root, read, write, docker, study, reserve, GiB
from elt_environment.agent_worker import SHORTLIST_AGENTS
from elt_environment.runner import AGENTS, AgentConfig, agent_image
from elt_environment.probe import ProbeConfig

AUDIT = {
    "spider": (
        "agents/spider-agent/spider_agent/agent/agents.py",
        "Observation cap retained. Direct bridge transport. Provider failure used to delete two messages.",
        "Stop overflow and preserve history on other retries. Log pre-cap observations.",
    ),
    "swe": (
        "agents/swe-agent/config/elt_fc.yaml",
        "LastNObservations masks older non-demo observations except the first, with tag overrides. n=25.",
        "Keep processor. Record native history and masked indices. Check runtime LiteLLM request.",
    ),
    "openhands": (
        "agents/openhands/run.py",
        "OpenHands 1.66.0 explicit LLM condenser at 48 events or 32000 target tokens, keep_first=2.",
        "Pass condenser=None. SDK source field defaults to None. Check server-side history.",
    ),
    "codex": (
        "src/elt_environment/agent_worker.py",
        "OpenAI Agents 0.22.3 uses local continuation history with tool results.",
        "No explicit summarizer found. Check SDK effective requests and tools.",
    ),
    "claude": (
        "src/elt_environment/agent_worker.py",
        "Claude Agent SDK 0.2.160 and Claude Code 2.1.282 manage conversation inside the worker.",
        "Set DISABLE_AUTO_COMPACT and DISABLE_COMPACT. Runtime enforcement unverified.",
    ),
    "pi": (
        "agents/pi/run.py",
        "Pi 1.8.0 compaction reserve did not disable compaction.",
        "Set compaction.enabled=false. AgentSession._checkCompaction returns early when disabled.",
    ),
    "mini-swe": (
        "agents/mini-swe/run.py",
        "mini-SWE-agent 2.4.6 DefaultAgent and LocalEnvironment with native templates.",
        "No explicit summary in launcher. Inspect SDK history and observation excerpts.",
    ),
    "opencode": (
        "agents/opencode/run.py",
        "OpenCode 2.4.6 background compaction disabled, auto default unspecified.",
        "Disable both auto and background. Both keys present in pinned ConfigCompaction.Info schema.",
    ),
    "codex-cli": (
        "agents/codex-cli/run.py",
        "Threshold was 85 percent of available input. Remote compaction unsupported.",
        "Set signed 64-bit maximum threshold. Check for SDK clamping and forced compaction.",
    ),
    "deep-agents": (
        "agents/deep-agents/run.py",
        "Deep Agents 0.7.46 creates summarization middleware. Oversized outputs offload to files.",
        "Exclude SummarizationMiddleware via harness profile. Keep 120000-byte shell backend and native offload.",
    ),
    "minimax-code": (
        "agents/minimax-code/run.py",
        "MiniMax Code 0.8.5 has local automatic and overflow recovery compaction.",
        "Pinned 0.8.5 clips custom thresholds. Patch the single automatic shouldStart predicate and fail the image build on source drift. Verify runtime separately.",
    ),
}


def main():
    assert set(AGENTS) == set(AUDIT)
    cfg = root / "configs"
    data = {}
    for a, (path, old, new) in AUDIT.items():
        img = agent_image(AgentConfig(agent=a), "duckdb")
        data[a] = dict(
            path=path,
            sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            baseline=old,
            intervention=new,
            status="unverified",
            image=img,
            image_id=docker("images", "--no-trunc", "-q", img) or None,
        )
        if a in SHORTLIST_AGENTS:
            helper = Path("agents/common/duckdb_client.py")
            data[a]["shared_client"] = {
                "path": str(helper),
                "sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
            }
        write(cfg / "harness_configs" / (a + ".json"), data[a])
    write(cfg / "context_management_audit.json", data)
    c = ProbeConfig()
    assert (c.context_length, c.max_tokens, c.max_turns, c.agent_timeout_s) == (
        65536,
        10240,
        100,
        7200,
    )
    write(
        cfg / "experiment.json",
        dict(
            model=os.environ["ELT_PILOT_MODEL"],
            model_path=c.model_path,
            renderer="tml_v0",
            tokenizer="H200k via Tinker Cookbook",
            turn_limit=c.max_turns,
            timeout_s=c.agent_timeout_s,
            temperature=c.temperature,
            context=c.context_length,
            max_generation=c.max_tokens,
            input_budget=c.context_length - c.max_tokens,
            seed=42,
            repeat=1,
            windows=[32768, 65536, 131072, 262144],
            agent_feedback=False,
            differences=[
                "CLI defaults to Inkling 2 Small. User confirmed study Mini checkpoint.",
                "Dynamic timeout in suite replaced by requested 7200 seconds for agents only. Grader deadline unchanged.",
                "Automatic rerun of unscored suite attempts suppressed. Preserve each infrastructure attempt separately.",
            ],
        ),
    )
    vm = psutil.virtual_memory()
    write(
        cfg / "environment.json",
        dict(
            python=sys.version,
            commits={
                d.name: subprocess.check_output(
                    ["git", "-C", d, "rev-parse", "HEAD"], text=True
                ).strip()
                for d in study.iterdir()
                if d.is_dir()
            },
            bench_patch=hashlib.sha256(
                Path("docs/elt-bench-study-inputs.patch").read_bytes()
            ).hexdigest(),
            connectors=versions(),
            available_cores=len(os.sched_getaffinity(0)),
            physical_bytes=vm.total,
            available_bytes=vm.available,
            used_bytes=vm.used,
            results_disk_free=shutil.disk_usage(root).free,
            docker_disk_free=shutil.disk_usage("/var/lib/docker".rsplit("/", 1)[0]).free,
        ),
    )
    write(
        cfg / "docker_config.json",
        dict(
            host_reserve_bytes=int(reserve),
            docker_memory_bytes=int(docker("info", "--format", "{{.MemTotal}}")),
            preflight_concurrency=1,
            selected_capacity=None,
            inference_throughput=None,
            api_limits=None,
            policy="Preflight serial. Reserve max(10% physical,4 GiB). Charge measured per-harness peak with a 25% margin and a 6 GiB floor. Require validated CPU, disk and inference cap before scale-up.",
        ),
    )


if __name__ == "__main__":
    main()
