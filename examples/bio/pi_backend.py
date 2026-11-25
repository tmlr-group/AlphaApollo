"""Model routing shared by the Bio launchers that use Pi."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .pi_profile import PiProfile

BioPiAgent = Literal["codex_via_pi", "pi"]


def pi_model_provider(agent: str, model: str) -> str | None:
    """Pin a native Pi run to the configured provider before launching it."""
    if agent == "codex_via_pi":
        return None
    if agent != "pi":
        raise ValueError("Bio agent must be 'pi' or 'codex_via_pi'")
    provider, _, model_id = model.partition("/")
    if not provider.strip() or not model_id.strip():
        raise ValueError("native Pi requires a model in provider/model format")
    return provider


def validate_pi_audit_route(
    agent: str,
    model: str,
    *,
    api: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> None:
    if agent != "pi":
        raise ValueError("Pi provider audit requires runtime.agent='pi'")
    if api is None and environment is not None:
        from alphaapollo.reasoning.agents.external.agents.pi import probe_pi_model_api

        provider = pi_model_provider(agent, model)
        assert provider is not None
        api = probe_pi_model_api(provider=provider, model=model, env=environment)
    if api is not None and api != "openai-completions":
        raise ValueError(f"Pi provider audit requires the openai-completions API, got {api!r}")


def pi_network_environment() -> dict[str, str]:
    """Preserve auth/network state and make the MCP child import this worktree."""

    env = dict(os.environ)
    env.setdefault("NODE_USE_ENV_PROXY", "1")
    repository = str(Path(__file__).resolve().parents[2])
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repository}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repository
    )
    for uppercase, lowercase in (
        ("HTTP_PROXY", "http_proxy"),
        ("HTTPS_PROXY", "https_proxy"),
        ("ALL_PROXY", "all_proxy"),
        ("NO_PROXY", "no_proxy"),
    ):
        if uppercase not in env and lowercase in env:
            env[uppercase] = env[lowercase]
    return env


@contextmanager
def pi_profile_environment(
    profile: PiProfile | None, environment: Mapping[str, str], run_dir: Path
) -> Iterator[Mapping[str, str]]:
    """Stage an explicit profile for the run and remove its private files when it ends."""
    if profile is None:
        yield environment
        return
    with tempfile.TemporaryDirectory(prefix=".pi-profile-", dir=run_dir) as staging:
        agent_dir = profile.stage(Path(staging) / "agent")
        (run_dir / "pi-profile.json").write_text(
            json.dumps(profile.provenance, indent=2) + "\n", encoding="utf-8"
        )
        yield {**environment, "PI_CODING_AGENT_DIR": str(agent_dir)}
