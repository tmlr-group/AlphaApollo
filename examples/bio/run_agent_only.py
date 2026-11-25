"""Run a public Bio ranking task until the external agent returns a valid solution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.domains.bio.runtime.evolution import ProposalContext, RankingStrategy
from alphaapollo.domains.bio.tools import BIO_TOOL_IDS
from alphaapollo.domains.bio.tools.mcp import bio_external_bridge, load_bio_executor
from alphaapollo.workflows.config import compose_config_mapping

from .agent import ExternalAgentRankingProposer, build_bio_external_agent_runtime
from .pi_backend import (
    BioPiAgent,
    pi_model_provider,
    pi_network_environment,
    pi_profile_environment,
)
from .pi_profile import load_pi_profile
from .prompts import BioPromptConfig


class AgentOnlyConfig(BaseModel):
    """No round field: normal completion requires a final, validated solution."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    version: Literal[1] = 1
    agent: BioPiAgent = "codex_via_pi"
    model: str = Field(min_length=1)
    reasoning_effort: str = Field(min_length=1)
    timeout_s: float = Field(gt=0)
    candidates: list[str] = Field(min_length=1)
    public_evidence: dict[str, Any]
    prompts: dict[str, str] = Field(default_factory=dict)
    tools: list[str] = Field(default_factory=list)
    tool_factory: str | None = None
    tool_config: str | None = None
    output_directory: str = Field(min_length=1)
    pi_settings: str | None = Field(default=None, min_length=1)
    pi_models: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_episode(self):
        pi_model_provider(self.agent, self.model)
        if (self.pi_settings is None) != (self.pi_models is None):
            raise ValueError("pi_settings and pi_models must be supplied together")
        if self.pi_settings is not None and self.agent != "pi":
            raise ValueError("Pi profile requires agent='pi'")
        if len(set(self.candidates)) != len(self.candidates) or any(
            not x.strip() for x in self.candidates
        ):
            raise ValueError("candidates must be unique non-empty IDs")
        if len(set(self.tools)) != len(self.tools) or not set(self.tools).issubset(BIO_TOOL_IDS):
            raise ValueError("tools must be unique registered Bio tool IDs")
        if set(self.tools) & {"state_predict", "benchmark_validate"}:
            raise ValueError("Agent-only cannot grant STATE or benchmark evaluation")
        if self.tools:
            if not self.tool_factory or not self.tool_config:
                raise ValueError("selected tools require tool_factory and tool_config")
        elif self.tool_factory is not None or self.tool_config is not None:
            raise ValueError("tool bindings require a non-empty tools list")
        BioPromptConfig.from_mapping(self.prompts)
        json.dumps(self.public_evidence, allow_nan=False)
        return self


def run(config: AgentOnlyConfig, *, source: Path, validate_only: bool = False) -> Path | str:
    """Use one continuous agent session; tool calls do not consume reasoning rounds."""

    source = source.resolve()
    directory = (source.parent / config.output_directory).resolve()
    prompts = BioPromptConfig.from_mapping(config.prompts)
    # Preserve the implicit legacy provider in old resolved configs and digests.
    excluded = {"pi_settings", "pi_models"}
    if config.agent == "codex_via_pi":
        excluded.add("agent")
    resolved = config.model_dump(mode="json", exclude=excluded)
    profile = None
    environment = {}
    if config.pi_settings is not None and config.pi_models is not None:
        settings_path = (source.parent / Path(config.pi_settings).expanduser()).resolve()
        models_path = (source.parent / Path(config.pi_models).expanduser()).resolve()
        environment = pi_network_environment()
        profile = load_pi_profile(
            settings_path,
            models_path,
            config.model,
            environment=None if validate_only else environment,
        )
        resolved.update(pi_settings=str(settings_path), pi_models=str(models_path))
    resolved["prompts"] = prompts.to_mapping()
    resolved["output_directory"] = str(directory)
    bridge = None
    if config.tools:
        tool_config = (source.parent / config.tool_config).resolve()
        executor = load_bio_executor(config.tool_factory, tool_config)
        if not set(config.tools).issubset(executor.allowed_tool_ids):
            raise ValueError("configured tools are not granted by the supplied executor")
        resolved["tool_config"] = str(tool_config)
        resolved["tool_config_sha256"] = hashlib.sha256(tool_config.read_bytes()).hexdigest()
        bridge = bio_external_bridge(
            factory=config.tool_factory,
            config=tool_config,
            tool_ids=config.tools,
            max_tool_calls=None,
        )
    digest = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
    if validate_only:
        return digest
    output = directory / "solution.json"
    if output.exists():
        raise FileExistsError(
            "output_directory already contains a solution; choose a new directory"
        )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "resolved-config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    session_options: dict[str, Any] = {
        "thinking": config.reasoning_effort,
        "timeout_s": config.timeout_s,
    }
    if config.agent == "pi":
        session_options["provider"] = pi_model_provider(config.agent, config.model)
    with pi_profile_environment(profile, environment, directory) as child_environment:
        if profile is not None:
            session_options["env"] = child_environment
        runtime = build_bio_external_agent_runtime(
            agent=config.agent,
            model=config.model,
            bridge=bridge,
            session_options=session_options,
            workspace_root=directory / "agent-workspaces",
            keep_workspaces=True,
        )
        try:
            proposer = ExternalAgentRankingProposer(
                runtime,
                candidates=config.candidates,
                tool_ids=config.tools,
                prompts=prompts,
                require_tool_use=False,
                solution_only=True,
                task_context={"public_evidence": config.public_evidence},
            )
            result = proposer(
                ProposalContext(
                    accepted_head=RankingStrategy(
                        strategy_id="public-seed",
                        ranking=tuple(config.candidates),
                        revision=0,
                    )
                )
            )
        finally:
            runtime.close()
    output.write_text(
        json.dumps(
            {
                "solution": {"ranking": list(result.ranking), "rationale": result.rationale},
                "termination": "solution",
                "config_digest": digest,
            },
            indent=2,
        )
        + "\n"
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args(argv)
    config = AgentOnlyConfig.model_validate(compose_config_mapping(args.config))
    print(run(config, source=args.config, validate_only=args.validate_config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
