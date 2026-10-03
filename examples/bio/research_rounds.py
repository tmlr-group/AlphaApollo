"""Fresh external-agent sessions for evidence-checked adaptive STATE rounds."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.bio.evolution import ProposalContext, RankingStrategy
from alphaapollo.common.execution.tools.bio.mcp import bio_external_bridge
from alphaapollo.common.execution.tools.bio.research_protocol import (
    ResearchJournal,
    ResearchProtocolConfig,
)

from .adaptive_vc import AdaptiveVCBudgetLedger
from .agent import (
    AgentProposalTrace,
    ExternalAgentRankingProposer,
    build_bio_external_agent_runtime,
)
from .prompts import BioPromptConfig

_INSTRUCTION = (
    "This is one hypothesis_loop_v1 research round. Use any granted analysis or retrieval "
    "tools to examine evidence before planning and after STATE. Call record_experiment_plan with "
    "your hypothesis, ordered candidate_ids, predicted_observation and falsification_condition. "
    "Then call state_predict exactly once with the same ordered candidates. Finally call "
    "record_experiment_interpretation with an interpretation and 1-20 distinct candidate "
    "claims. Each claim uses candidate_id, the returned response_manifest_artifact_id as "
    "response_artifact_id, and the exact numeric effects value (do not round). Correct rejected "
    "claims without repeating STATE. After the interpretation is accepted, return your ranking. "
    "Extra tools do not permit extra STATE calls. All tool attempts, including analysis, "
    "retrieval, rejected calls and the two record tools, share this round's "
    "tool budget. Hidden evaluation is released only after every research round is complete."
)


def run_research_rounds(
    *,
    run_dir: Path,
    run_id: str,
    protocol: ResearchProtocolConfig,
    bridge_payload: Mapping[str, Any],
    tool_ids: tuple[str, ...],
    ledger: AdaptiveVCBudgetLedger,
    rounds: int,
    seed: RankingStrategy,
    candidates: Sequence[str],
    agent: str,
    model: str,
    thinking: str,
    session_timeout_s: float,
    network_environment: Mapping[str, str],
    prompts: BioPromptConfig,
    task_context: Mapping[str, Any],
    proposal_top_k: int,
) -> tuple[RankingStrategy, tuple[AgentProposalTrace, ...], list[dict[str, Any]]]:
    journal = ResearchJournal(run_dir / "research-rounds.json")
    journal.initialize(run_id)
    traces: list[AgentProposalTrace] = []
    head = seed
    for round_index in range(1, rounds):
        binding = journal.open_round(run_id, max_tool_calls=protocol.max_tool_calls_per_inference)
        config_path = run_dir / f"adaptive-state-round-{round_index}.json"
        payload = {
            **bridge_payload,
            "allowed_tool_ids": list(tool_ids),
            "granted_artifacts": [
                *bridge_payload.get("granted_artifacts", []),
                *journal.granted_artifacts(),
            ],
            "research_round": {
                "journal": str(journal.path.resolve()),
                "binding": asdict(binding),
            },
        }
        config_path.touch(mode=0o600, exist_ok=False)
        config_path.write_text(json.dumps(payload, allow_nan=False))
        runtime = None
        try:
            bridge = bio_external_bridge(
                factory="examples.bio.adaptive_vc:create_adaptive_state_executor",
                config=config_path,
                tool_ids=tool_ids,
                max_tool_calls=protocol.max_tool_calls_per_inference,
            )
            runtime = build_bio_external_agent_runtime(
                agent=agent,
                model=model,
                bridge=bridge,
                session_options={
                    "thinking": thinking,
                    "timeout_s": session_timeout_s,
                    "env": dict(network_environment),
                },
                workspace_root=run_dir / "agent-workspaces" / f"round-{round_index}",
            )
            proposer = ExternalAgentRankingProposer(
                runtime,
                candidates=candidates,
                tool_ids=tool_ids,
                task_prefix=f"research-round-{round_index}",
                audit_directory=run_dir / "agent-audit" / f"round-{round_index}",
                require_tool_use=True,
                prompts=prompts,
                task_context={
                    **task_context,
                    "feedback_mode": "evidence_only",
                    "discovery_budget_count": proposal_top_k,
                    "research_protocol": protocol.name,
                    "research_instruction": _INSTRUCTION,
                    "research_round": round_index,
                    "max_tool_calls_per_inference": protocol.max_tool_calls_per_inference,
                    "prior_research_records": journal.public_records()[:-1],
                    "state_rounds_total": rounds,
                    "state_rounds_remaining": 1,
                },
                task_context_provider=lambda: {
                    "vc_evidence": {
                        key: value
                        for key, value in ledger.snapshot().items()
                        if key in {"budget", "evidence"}
                    }
                },
                trace_sink=traces.append,
                proposal_top_k=proposal_top_k,
            )
            head = proposer(
                ProposalContext(
                    accepted_head=head, gold_free_artifact_refs=head.state_evidence_refs
                )
            )
            snapshot = ledger.snapshot()
            if len(snapshot["calls"]) != round_index + 1 or any(
                call["status"] != "completed" for call in snapshot["calls"]
            ):
                raise RuntimeError("research round did not complete exactly one STATE inference")
            journal.close_round(binding)
        except BaseException:
            journal.incomplete(binding, "round_incomplete")
            raise
        finally:
            if runtime is not None:
                runtime.close()
    return head, tuple(traces), journal.public_records()
