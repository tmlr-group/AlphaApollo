"""FlashInfer-only composition of existing Apollo runtime, Pi and NCU MCP."""

import os
import sys
from pathlib import Path

from flashinfer_bench.skills.registry import verify


def make_runtime(config):
    from alphaapollo.reasoning.agents.external.agents.pi import PiSession
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    ncu_config = config["ncu_config"]
    if ncu_config is not None and (not isinstance(ncu_config, str) or not ncu_config.strip()):
        raise ValueError("ncu_config must be a nonempty path or explicit null when unavailable")
    tools = ("read", "write", "edit", "bash", "grep", "find", "ls")
    mcp_servers = {}
    if ncu_config is not None:
        tools += ("ncu_profile", "ncu_report")
        mcp_servers["flashinfer_ncu"] = {
            "command": sys.executable,
            "args": [
                str(Path(__file__).resolve().parents[1] / "tools/ncu/ncu_mcp.py"),
                "--config",
                ncu_config,
            ],
        }
    skill_paths = verify(config["skills_directory"])
    audit = Path(config["audit_directory"]).resolve()
    audit.mkdir(parents=True, exist_ok=True, mode=0o700)
    extra = [arg for p in skill_paths for arg in ("--skill", str(p))]
    env = dict(os.environ)
    env.update(config.get("environment", {}))

    def session():
        return PiSession(
            cli=config["pi_cli"],
            model=config["model"],
            provider=config["provider"],
            thinking=config["thinking"],
            timeout_s=None,
            tokenize_timeout_s=config.get("tokenize_timeout_s"),
            tool_mode="allowlist",
            tools=tools,
            isolate_discovery=True,
            continuation=config.get("reuse_session", True),
            max_turns=config["max_turns"],
            context_limit=config["context_limit"],
            sampling=config["sampling"],
            audit_directory=audit,
            extra_args=extra,
            env=env,
            mcp_servers=mcp_servers,
        )

    return ExternalAgentRuntime(
        session,
        agent="pi",
        model=config["model"],
        workspace_root=config["workspace_root"],
        keep_workspaces=True,
        candidate_file="main.py",
        reuse_workspace=True,
        reuse_session=config.get("reuse_session", True),
        concurrency=1,
    )
