"""External-agent composition for Apollo-Bio ranking evolution.

The latest main runtime gives an external agent ownership of its multi-turn
reasoning loop.  Scientific tools are supplied through the MCP declaration
created by :mod:`alphaapollo.common.execution.tools.bio.mcp`; the final answer is
parsed into a coordinator-owned immutable strategy revision.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from alphaapollo.common.execution.bio.evolution import ProposalContext, RankingStrategy
from alphaapollo.common.execution.tools.bio import BIO_TOOL_IDS, CORE_BIO_TOOL_IDS
from alphaapollo.common.execution.tools.bio.mcp import BIO_BRIDGE_SERVER_NAME
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
)
from alphaapollo.workflows.config import ResourceConfig, RoleConfig, StepConfig, WorkflowConfig
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.records import Workflow, WorkflowInput
from alphaapollo.workflows.resources import compose_external_runtime

from .prompts import BioPromptConfig

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)


class _AgentProposal(BaseModel):
    model_config = _STRICT

    ranking: tuple[str, ...]
    rationale: str
    scratchpad: str | None = None
    evidence_refs: tuple[str, ...] = ()

    @field_validator("evidence_refs")
    @classmethod
    def _valid_evidence_refs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)) or any(not ref.strip() for ref in value):
            raise ValueError("evidence_refs must contain unique non-empty artifact IDs")
        return value

    @field_validator("rationale", mode="before")
    @classmethod
    def _structured_rationale(cls, value: Any) -> Any:
        if isinstance(value, dict):
            if not value:
                raise ValueError("structured rationale must be non-empty")
            return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return value

    @field_validator("ranking")
    @classmethod
    def _valid_ranking(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(value) != len(set(value)):
            raise ValueError("ranking must contain unique candidates")
        if any(not item.strip() for item in value):
            raise ValueError("ranking candidates must be non-empty")
        return value


class _AgentSolution(BaseModel):
    model_config = _STRICT

    solution: _AgentProposal


@dataclass(frozen=True, slots=True)
class AgentToolEvidence:
    """One model-issued scientific-tool call and its redacted observation."""

    call_id: str
    tool_id: str
    arguments: Mapping[str, Any]
    observation: str
    artifact_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentProposalTrace:
    """The evidence trail behind one immutable ranking proposal."""

    task_id: str
    strategy_id: str
    rationale: str
    tool_evidence: tuple[AgentToolEvidence, ...]
    termination_reason: str
    cited_artifact_refs: tuple[str, ...] = ()


def bio_external_runtime_config(
    *,
    agent: str,
    model: str,
    bridge: Mapping[str, Any] | None,
    session_options: Mapping[str, Any] | None = None,
    workspace_root: Path | str | None = None,
    keep_workspaces: bool = False,
    concurrency: int = 1,
) -> ResourceConfig:
    """Resolve Bio tool isolation into the shared external runtime contract."""

    options = _bio_session_options(
        agent=agent,
        bridge=bridge,
        supplied=session_options,
    )
    return ResourceConfig(
        type="external",
        options={
            "agent": agent,
            "model": model,
            "session": options,
            "workspace_root": str(workspace_root) if workspace_root is not None else None,
            "keep_workspaces": keep_workspaces,
            "concurrency": concurrency,
        },
    )


def build_bio_external_agent_runtime(
    *,
    agent: str,
    model: str,
    bridge: Mapping[str, Any] | None,
    session_options: Mapping[str, Any] | None = None,
    workspace_root: Path | str | None = None,
    keep_workspaces: bool = False,
    concurrency: int = 1,
) -> ExternalAgentRuntime:
    """Compose the repository ExternalAgentRuntime with only Bio MCP tools."""
    return compose_external_runtime(
        bio_external_runtime_config(
            agent=agent,
            model=model,
            bridge=bridge,
            session_options=session_options,
            workspace_root=workspace_root,
            keep_workspaces=keep_workspaces,
            concurrency=concurrency,
        )
    )


class ExternalAgentRankingProposer:
    """Turn a gold-free evolution context into a complete ranking revision."""

    def __init__(
        self,
        runtime: ExternalAgentRuntime,
        *,
        candidates: Sequence[str],
        tool_ids: Sequence[str] = CORE_BIO_TOOL_IDS,
        task_prefix: str = "apollo-bio-evolve",
        task_context: Mapping[str, Any] | None = None,
        task_context_provider: Callable[[], Mapping[str, Any]] | None = None,
        trace_sink: Callable[[AgentProposalTrace], None] | None = None,
        proposal_top_k: int | None = None,
        candidate_label: str = "genes",
        reasoning_context_provider: (
            Callable[[ProposalContext], Sequence[Mapping[str, Any]]] | None
        ) = None,
        scratchpad_sink: Callable[[str, str], None] | None = None,
        aggregate_history_window: int | None = None,
        prompts: BioPromptConfig | None = None,
        require_tool_use: bool = True,
        require_evidence_refs: bool = False,
        solution_only: bool = False,
        audit_directory: Path | None = None,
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
            (not selected and require_tool_use)
            or len(selected) != len(set(selected))
            or not set(selected).issubset(BIO_TOOL_IDS)
        ):
            raise ValueError("tool_ids must be unique Apollo-Bio tools")
        if not task_prefix.strip():
            raise ValueError("task_prefix must be non-empty")
        if proposal_top_k is not None and (
            isinstance(proposal_top_k, bool)
            or not isinstance(proposal_top_k, int)
            or not 1 <= proposal_top_k <= len(canonical)
        ):
            raise ValueError("proposal_top_k must be between one and the candidate count")
        self._candidates = canonical
        self._tools = selected
        if solution_only and "state_predict" in selected:
            raise ValueError("Agent-only solution mode cannot grant state_predict")
        self._require_tool_use = require_tool_use
        self._require_evidence_refs = require_evidence_refs
        self._solution_only = solution_only
        self._task_prefix = task_prefix
        try:
            self._task_context = json.loads(json.dumps(dict(task_context or {}), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("task_context must contain plain finite JSON values") from exc
        self._audit_directory = audit_directory
        self._trace_sink = trace_sink
        if task_context_provider is not None and not callable(task_context_provider):
            raise TypeError("task_context_provider must be callable")
        self._task_context_provider = task_context_provider
        self._proposal_top_k = proposal_top_k
        if not isinstance(candidate_label, str) or not candidate_label.strip():
            raise ValueError("candidate_label must be non-empty")
        self._candidate_label = candidate_label.strip()
        if aggregate_history_window is not None and (
            isinstance(aggregate_history_window, bool)
            or not isinstance(aggregate_history_window, int)
            or aggregate_history_window < 0
        ):
            raise ValueError("aggregate_history_window must be a non-negative integer")
        self._reasoning_context_provider = reasoning_context_provider
        self._scratchpad_sink = scratchpad_sink
        self._aggregate_history_window = aggregate_history_window
        self._prompts = prompts if prompts is not None else BioPromptConfig.from_mapping()
        self._workflow = Workflow.from_config(
            WorkflowConfig(
                version=1,
                name="apollo-bio-ranking-proposal",
                roles=(
                    RoleConfig(
                        id="scientist",
                        target="solver",
                        system_prompt=self._prompts.system,
                        tools=selected,
                        input_template="{problem}",
                    ),
                ),
                steps=(
                    StepConfig(
                        id="propose-ranking",
                        kind="agent",
                        role="scientist",
                        output=True,
                    ),
                ),
                entry_step="propose-ranking",
            )
        )
        self._executor = WorkflowExecutor(
            self._workflow,
            runtimes={"solver": runtime},
            verifiers={},
        )

    def __call__(self, context: ProposalContext) -> RankingStrategy:
        if not isinstance(context, ProposalContext):
            context = ProposalContext.model_validate(context, strict=True)
        revision = context.accepted_head.revision + 1
        task_id = f"{self._task_prefix}-{revision}-{uuid.uuid4().hex[:8]}"
        reasoning_memory = (
            None
            if self._reasoning_context_provider is None
            else tuple(self._reasoning_context_provider(context))
        )
        prompt = _proposal_prompt(
            context,
            self._candidates,
            self._current_task_context(),
            self._proposal_top_k,
            self._candidate_label,
            reasoning_memory,
            self._aggregate_history_window,
            prompts=self._prompts,
            solution_only=self._solution_only,
            require_evidence_refs=self._require_evidence_refs,
        )
        if self._audit_directory is not None:
            self._audit_directory.mkdir(parents=True, exist_ok=True)
            (self._audit_directory / f"{task_id}.input.json").write_text(
                json.dumps(
                    {"system": self._prompts.system, "prompt": prompt, "tools": list(self._tools)},
                    indent=2,
                )
            )
        workflow_result = self._executor.run(
            WorkflowInput(
                input_id=task_id,
                problem=prompt,
                metadata={
                    "bio_task": "gene_hit_ranking",
                    "strategy_revision": revision,
                },
            )
        )
        result = workflow_result.output
        if not isinstance(result, AgentResult):
            raise RuntimeError("generic workflow did not produce an Agent result")
        if self._audit_directory is not None:
            (self._audit_directory / f"{task_id}.output.json").write_text(
                json.dumps(result, default=_audit_json, indent=2)
            )
        if result.termination_reason != "final":
            raise RuntimeError("external agent did not complete a proposal")
        proposal = _parse_proposal(result.final_text, solution_only=self._solution_only)
        if self._proposal_top_k is None:
            if len(proposal.ranking) != len(self._candidates) or set(proposal.ranking) != set(
                self._candidates
            ):
                raise ValueError("external agent ranking must cover every frozen candidate once")
            complete_ranking = proposal.ranking
        else:
            if len(proposal.ranking) != self._proposal_top_k or not set(proposal.ranking).issubset(
                self._candidates
            ):
                raise ValueError("external agent top-k proposal has invalid candidates or length")
            prioritized = set(proposal.ranking)
            complete_ranking = (
                *proposal.ranking,
                *(gene for gene in context.accepted_head.ranking if gene not in prioritized),
            )
        evidence = tuple(item for item in _tool_evidence(result) if item.tool_id in self._tools)
        if self._require_tool_use and not evidence:
            raise RuntimeError("external agent proposal did not use a granted scientific tool")
        evidence_refs = tuple(
            dict.fromkeys(
                (
                    *context.gold_free_artifact_refs,
                    *(ref for item in evidence for ref in item.artifact_refs),
                )
            )
        )
        if self._require_evidence_refs and not proposal.evidence_refs:
            raise ValueError("external agent proposal must cite supporting evidence_refs")
        unknown_refs = set(proposal.evidence_refs).difference(evidence_refs)
        if unknown_refs:
            raise ValueError(
                f"external agent cited unavailable artifacts: {sorted(unknown_refs)!r}"
            )
        if self._scratchpad_sink is not None:
            if proposal.scratchpad is None:
                raise ValueError("full memory profile requires a scratchpad in the proposal")
            self._scratchpad_sink(proposal.scratchpad, result.task_id)
        attempt_suffix = "" if context.attempt_index == 1 else f"-a{context.attempt_index}"
        strategy = RankingStrategy(
            strategy_id=f"{context.accepted_head.strategy_id}-r{revision}{attempt_suffix}",
            ranking=complete_ranking,
            parent_id=context.accepted_head.strategy_id,
            revision=revision,
            rationale=proposal.rationale,
            state_evidence_refs=evidence_refs,
        )
        if self._trace_sink is not None:
            self._trace_sink(
                AgentProposalTrace(
                    task_id=result.task_id,
                    strategy_id=strategy.strategy_id,
                    rationale=strategy.rationale,
                    tool_evidence=evidence,
                    termination_reason=result.termination_reason,
                    cited_artifact_refs=proposal.evidence_refs,
                )
            )
        return strategy

    def _current_task_context(self) -> Mapping[str, Any]:
        if self._task_context_provider is None:
            return self._task_context
        try:
            dynamic = json.loads(json.dumps(dict(self._task_context_provider()), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("dynamic task context must contain plain finite JSON values") from exc
        overlap = set(dynamic).intersection(self._task_context)
        if overlap:
            raise ValueError(f"dynamic task context cannot replace fixed keys: {sorted(overlap)!r}")
        return {**self._task_context, **dynamic}


def _bio_session_options(
    *,
    agent: str,
    bridge: Mapping[str, Any] | None,
    supplied: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if bridge is not None and (not isinstance(bridge, Mapping) or "command" not in bridge):
        raise ValueError("bridge must be a normalized stdio MCP declaration")
    options = dict(supplied or {})
    if options.pop("mcp_servers", None):
        raise ValueError("Apollo-Bio external sessions cannot add non-Bio MCP servers")
    if options.get("extra_args"):
        raise ValueError("Apollo-Bio external sessions cannot add unchecked CLI arguments")
    options["mcp_servers"] = {} if bridge is None else {BIO_BRIDGE_SERVER_NAME: dict(bridge)}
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
    elif agent in {"pi", "codex_via_pi"}:
        mode = options.get("tool_mode", "no_builtin")
        if mode != "no_builtin":
            raise ValueError(f"bridged {agent} requires tool_mode='no_builtin'")
        options["tool_mode"] = mode
        # Keep only the explicitly loaded Bio bridge, independent of user pi plugins.
        options["extra_args"] = (
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
        )
    else:
        raise ValueError("Apollo-Bio MCP execution supports claude_code, pi, or codex_via_pi")
    return options


def _proposal_prompt(
    context: ProposalContext,
    candidates: tuple[str, ...],
    task_context: Mapping[str, Any],
    proposal_top_k: int | None,
    candidate_label: str,
    reasoning_memory: Sequence[Mapping[str, Any]] | None = None,
    aggregate_history_window: int | None = None,
    *,
    prompts: BioPromptConfig | None = None,
    solution_only: bool = False,
    require_evidence_refs: bool = False,
) -> str:
    prompts = prompts if prompts is not None else BioPromptConfig.from_mapping()
    history = context.aggregate_history
    if aggregate_history_window is not None:
        history = history[-aggregate_history_window:] if aggregate_history_window else ()
    payload = {
        "accepted_head": context.accepted_head.model_dump(mode="json"),
        "attempt_index": context.attempt_index,
        "aggregate_history": [item.model_dump(mode="json") for item in history],
        "gold_free_artifact_refs": list(context.gold_free_artifact_refs),
        "frozen_candidates": list(candidates),
        "task_context": dict(task_context),
    }
    if reasoning_memory is not None:
        try:
            payload["reasoning_memory"] = json.loads(
                json.dumps(list(reasoning_memory), allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("reasoning memory must contain plain finite JSON values") from exc
    output_contract = (
        f"Return exactly {proposal_top_k} unique priority {candidate_label} in ranking; "
        "the trusted "
        "coordinator will preserve the accepted order for all remaining candidates."
        if proposal_top_k is not None
        else (
            f"Return all {len(candidates)} frozen candidates exactly once in ranking, "
            "not only the top hits."
        )
    )
    if solution_only:
        exploration_contract = prompts.agent_only_instruction
        output_contract += (
            ' Return one final JSON object: {"solution":{"ranking":[...],"rationale":"..."}}.'
        )
    elif task_context.get("feedback_mode") == "evidence_only":
        exploration_contract = prompts.evidence_only_instruction
    else:
        exploration_contract = prompts.aggregate_feedback_instruction
    if not solution_only:
        output_contract += (
            " Return exactly one JSON object with keys ranking and rationale, "
            + ("and evidence_refs, " if require_evidence_refs else "")
            + "plus scratchpad when requested. scratchpad must be a JSON string, never an object. "
            "rationale may be a string or a non-empty JSON object. "
            "Before submitting, check ranking length, uniqueness, and candidate membership."
        )
    if require_evidence_refs:
        output_contract += (
            " evidence_refs must be a non-empty JSON array of unique artifact IDs from "
            "gold_free_artifact_refs or granted tool results. Cite those IDs in the rationale "
            "beside the conclusions they support. Explain unresolved conflicts and "
            "why you stopped. "
            "An available artifact ID proves access, not the truth of your interpretation."
        )
    memory_contract = (
        "The reasoning_memory entries are coordinator-verified prior experiments. Treat each "
        "model_hypothesis as an untrusted explanation and each verified_observation plus decision "
        "as measured evidence. Do not repeat a tested_budget_prefix marked rejected. "
        if reasoning_memory is not None
        else ""
    )
    scratchpad_contract = (
        "Update the branch_scratchpad record into a concise scratchpad string and include it "
        "in the output JSON under key scratchpad. "
        if reasoning_memory is not None
        and any(item.get("domain") == "branch_scratchpad" for item in reasoning_memory)
        else ""
    )
    return prompts.spec.render_user(
        memory_contract=memory_contract,
        scratchpad_contract=scratchpad_contract,
        instruction=exploration_contract + " ",
        output_contract=output_contract,
        payload=json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )


def _tool_evidence(result: Any) -> tuple[AgentToolEvidence, ...]:
    observations: dict[str, str] = {}
    # External runtimes combine parallel results into one observation without a call ID.
    # Their reconstructed transcript already preserves each result's original identity.
    if result.turns:
        for message in result.turns[-1].generation_request.messages:
            if message.get("role") != "tool":
                continue
            call_id = message.get("tool_call_id")
            content = message.get("content")
            if isinstance(call_id, str) and isinstance(content, str):
                observations[call_id] = content
    calls: list[Any] = []
    for turn in result.turns:
        calls.extend(turn.generation_response.tool_calls)
        observation = turn.environment_transition.observation
        call_id = getattr(observation, "call_id", None)
        content = getattr(observation, "content", "")
        if isinstance(call_id, str) and isinstance(content, str):
            observations.setdefault(call_id, content)
    evidence: list[AgentToolEvidence] = []
    for call in calls:
        arguments = call.arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, Mapping):
            arguments = {}
        observation = observations.get(call.id, "")
        evidence.append(
            AgentToolEvidence(
                call_id=call.id,
                tool_id=call.name.rsplit("__", 1)[-1].rsplit(".", 1)[-1],
                arguments=dict(arguments),
                observation=observation,
                artifact_refs=_artifact_ids(observation),
            )
        )
    return tuple(evidence)


def _artifact_ids(content: str) -> tuple[str, ...]:
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return ()
    found: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            # MCP wraps artifact_get's JSON result in a serialized stdout field.
            stdout = item.get("stdout")
            if isinstance(stdout, str):
                try:
                    visit(json.loads(stdout))
                except json.JSONDecodeError:
                    pass
            artifact = item.get("artifact")
            if isinstance(artifact, Mapping) and isinstance(artifact.get("id"), str):
                found.append(artifact["id"])
            artifacts = item.get("artifacts")
            if isinstance(artifacts, list):
                for artifact in artifacts:
                    if isinstance(artifact, Mapping) and isinstance(artifact.get("id"), str):
                        found.append(artifact["id"])
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return tuple(dict.fromkeys(found))


def _parse_proposal(text: str, *, solution_only: bool = False) -> _AgentProposal:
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
            if solution_only:
                return _AgentSolution.model_validate_json(json.dumps(payload)).solution
            return _AgentProposal.model_validate_json(json.dumps(payload))
        except ValidationError as exc:
            raise ValueError("external agent proposal has an invalid schema") from exc
    raise ValueError("external agent response contains no JSON proposal")


__all__ = [
    "AgentProposalTrace",
    "AgentToolEvidence",
    "ExternalAgentRankingProposer",
    "build_bio_external_agent_runtime",
]


def _audit_json(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"unsupported audit value: {type(value).__name__}")
