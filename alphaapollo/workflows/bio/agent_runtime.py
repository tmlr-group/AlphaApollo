"""External-agent composition for Apollo-Bio proposal evolution.

The latest main runtime gives an external agent ownership of its multi-turn
reasoning loop.  Scientific tools are supplied through the MCP declaration
created by :mod:`alphaapollo.workflows.bio.external_bridge`; the final answer is
parsed into a coordinator-owned immutable strategy revision.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.reasoning.runtime.external import session_factory as registered_session_factory
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalAgentSession,
)

from .evolve import ProposalContext, RankingStrategy
from .external_bridge import BIO_BRIDGE_SERVER_NAME
from .scientific_tools import BIO_TOOL_IDS

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)


class _AgentProposal(BaseModel):
    model_config = _STRICT

    ranking: tuple[str, ...]
    rationale: str

    @field_validator("ranking")
    @classmethod
    def _valid_ranking(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(value) != len(set(value)):
            raise ValueError("ranking must contain unique candidates")
        if any(not item.strip() for item in value):
            raise ValueError("ranking candidates must be non-empty")
        return value


def build_bio_external_agent_runtime(
    *,
    agent: str,
    model: str,
    bridge: Mapping[str, Any],
    session_options: Mapping[str, Any] | None = None,
    workspace_root: Path | str | None = None,
    keep_workspaces: bool = False,
    concurrency: int = 1,
) -> ExternalAgentRuntime:
    """Compose the repository ExternalAgentRuntime with only Bio MCP tools."""

    options = _external_session_options(
        agent=agent,
        bridge=bridge,
        supplied=session_options,
    )
    return ExternalAgentRuntime(
        registered_session_factory(agent, options),
        agent=agent,
        model=model,
        workspace_root=workspace_root,
        keep_workspaces=keep_workspaces,
        concurrency=concurrency,
    )


def build_bio_external_runtime_from_session(
    session_factory: Callable[[], ExternalAgentSession],
    *,
    agent: str,
    model: str,
    workspace_root: Path | str | None = None,
    keep_workspaces: bool = False,
    concurrency: int = 1,
) -> ExternalAgentRuntime:
    """Testing/custom-provider seam when the session is already configured."""

    return ExternalAgentRuntime(
        session_factory,
        agent=agent,
        model=model,
        workspace_root=workspace_root,
        keep_workspaces=keep_workspaces,
        concurrency=concurrency,
    )


class ExternalAgentRankingProposer:
    """Turn a gold-free evolution context into a complete ranking revision."""

    def __init__(
        self,
        runtime: ExternalAgentRuntime,
        *,
        candidates: Sequence[str],
        tool_ids: Sequence[str] = BIO_TOOL_IDS,
        task_prefix: str = "apollo-bio-evolve",
    ) -> None:
        if not isinstance(runtime, ExternalAgentRuntime):
            raise TypeError("runtime must be an ExternalAgentRuntime")
        canonical = tuple(candidates)
        if (
            not canonical
            or len(canonical) != len(set(canonical))
            or any(not isinstance(item, str) or not item.strip() for item in canonical)
        ):
            raise ValueError("candidates must be unique non-empty strings")
        selected = tuple(tool_ids)
        if (
            not selected
            or len(selected) != len(set(selected))
            or not set(selected).issubset(BIO_TOOL_IDS)
        ):
            raise ValueError("tool_ids must be unique Apollo-Bio tools")
        if not task_prefix.strip():
            raise ValueError("task_prefix must be non-empty")
        self._runtime = runtime
        self._candidates = canonical
        self._tools = selected
        self._task_prefix = task_prefix

    def __call__(self, context: ProposalContext) -> RankingStrategy:
        if not isinstance(context, ProposalContext):
            context = ProposalContext.model_validate(context, strict=True)
        revision = context.accepted_head.revision + 1
        task_id = f"{self._task_prefix}-{revision}-{uuid.uuid4().hex[:8]}"
        result = self._runtime.run(
            AgentTask(
                task_id=task_id,
                system=_SYSTEM_PROMPT,
                prompt=_proposal_prompt(context, self._candidates),
                tools=self._tools,
                metadata={
                    "actor": "solver",
                    "bio_task": "gene_hit_ranking",
                    "strategy_revision": revision,
                },
            )
        )
        if result.termination_reason != "final":
            raise RuntimeError("external agent did not complete a proposal")
        proposal = _parse_proposal(result.final_text)
        if len(proposal.ranking) != len(self._candidates) or set(proposal.ranking) != set(
            self._candidates
        ):
            raise ValueError("external agent ranking must cover every frozen candidate once")
        return RankingStrategy(
            strategy_id=f"{context.accepted_head.strategy_id}-r{revision}",
            ranking=proposal.ranking,
            parent_id=context.accepted_head.strategy_id,
            revision=revision,
            rationale=proposal.rationale,
            state_evidence_refs=context.gold_free_artifact_refs,
        )


def _external_session_options(
    *,
    agent: str,
    bridge: Mapping[str, Any],
    supplied: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(bridge, Mapping) or "command" not in bridge:
        raise ValueError("bridge must be a normalized stdio MCP declaration")
    options = dict(supplied or {})
    if options.pop("mcp_servers", None):
        raise ValueError("Apollo-Bio external sessions cannot add non-Bio MCP servers")
    if options.get("extra_args"):
        raise ValueError("Apollo-Bio external sessions cannot add unchecked CLI arguments")
    options["mcp_servers"] = {BIO_BRIDGE_SERVER_NAME: dict(bridge)}
    if agent == "codex":
        raise ValueError(
            "latest-main CodexSession cannot disable native tools while MCP is enabled; "
            "Apollo-Bio requires an external agent with built-ins disabled"
        )
    if agent == "claude_code":
        if options.get("safe_mode", False) is not False:
            raise ValueError("bridged Claude Code requires safe_mode=False")
        options.setdefault("safe_mode", False)
        if options.get("tools"):
            raise ValueError("bridged Claude Code must disable all built-in tools")
        options["tools"] = ()
        options.setdefault("permission_mode", "bypassPermissions")
    elif agent == "pi":
        mode = options.get("tool_mode", "no_builtin")
        if mode != "no_builtin":
            raise ValueError("bridged pi requires tool_mode='no_builtin'")
        options["tool_mode"] = mode
    else:
        raise ValueError("Apollo-Bio MCP execution supports claude_code or pi")
    return options


def _proposal_prompt(context: ProposalContext, candidates: tuple[str, ...]) -> str:
    payload = {
        "accepted_head": context.accepted_head.model_dump(mode="json"),
        "aggregate_history": [item.model_dump(mode="json") for item in context.aggregate_history],
        "gold_free_artifact_refs": list(context.gold_free_artifact_refs),
        "frozen_candidates": list(candidates),
    }
    return (
        "Use the granted scientific tools to inspect STATE evidence and improve the accepted "
        "gene ranking. Analyze tool results before changing the proposal. Never infer hidden "
        "labels. Return exactly one JSON object with keys ranking and rationale.\n\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )


def _parse_proposal(text: str) -> _AgentProposal:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("external agent returned an empty proposal")
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        try:
            return _AgentProposal.model_validate_json(json.dumps(payload))
        except ValidationError as exc:
            raise ValueError("external agent proposal has an invalid schema") from exc
    raise ValueError("external agent response contains no JSON proposal")


_SYSTEM_PROMPT = """You are an Apollo-Bio discovery agent.
Your job is to improve a complete ranking over the frozen gene candidates.
Call the granted STATE and scientific tools, inspect their returned artifacts and aggregate
validation feedback, and revise the proposal. Hidden labels and final-test tools are unavailable.
Do not change the task, candidate set, split, evaluator, or metric."""


__all__ = [
    "ExternalAgentRankingProposer",
    "build_bio_external_agent_runtime",
    "build_bio_external_runtime_from_session",
]
