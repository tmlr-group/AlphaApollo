"""Evaluate frozen ranking strategies through Apollo-Bio scientific tools."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence
from typing import Any

from alphaapollo.common.artifacts.schemas import ProvenanceRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.bio.evolution import RankingStrategy, RevisionEvaluation
from alphaapollo.common.execution.tools.bio import BioScientificToolExecutor

_RANKING_TYPE = "application/vnd.alphaapollo.bio+json"
_REQUIRED_TOOLS = frozenset({"state_predict", "response_analyze", "benchmark_validate"})


class ScientificToolExecutionError(RuntimeError):
    """A typed scientific tool response prevented evaluation from completing."""

    def __init__(self, tool_id: str, code: str) -> None:
        self.tool_id = tool_id
        self.code = code
        super().__init__(f"{tool_id} failed: {code}")


class StateScientificToolClient:
    """Run STATE evidence generation and aggregate validation for one strategy.

    The benchmark executor is the trust boundary: it refuses validators that do
    not attest sandboxed execution and strips everything except aggregates.  The
    adapter never invokes, accepts, or exposes a final-test evaluator.
    """

    sandboxed = True

    def __init__(
        self,
        *,
        executor: BioScientificToolExecutor,
        artifact_store: ArtifactStore,
        basal_artifact_id: str,
        candidate_ids: Sequence[str],
        state_candidate_ids: Sequence[str] | None = None,
        session_id: str = "bio-state-evolve",
        cost_per_tool_call: float = 1.0,
    ) -> None:
        candidates = tuple(candidate_ids)
        if (
            not candidates
            or len(candidates) != len(set(candidates))
            or any(not isinstance(item, str) or not item.strip() for item in candidates)
        ):
            raise ValueError("candidate_ids must be unique non-empty strings")
        if not isinstance(basal_artifact_id, str) or not basal_artifact_id.strip():
            raise ValueError("basal_artifact_id must be non-empty")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be non-empty")
        state_candidates = (
            tuple(state_candidate_ids) if state_candidate_ids is not None else candidates
        )
        if (
            not state_candidates
            or len(state_candidates) != len(set(state_candidates))
            or any(not isinstance(item, str) or not item.strip() for item in state_candidates)
        ):
            raise ValueError("state_candidate_ids must be unique non-empty strings")
        if (
            isinstance(cost_per_tool_call, bool)
            or not isinstance(cost_per_tool_call, (int, float))
            or not math.isfinite(cost_per_tool_call)
            or cost_per_tool_call < 0
        ):
            raise ValueError("cost_per_tool_call must be a finite non-negative number")
        missing = _REQUIRED_TOOLS.difference(executor.allowed_tool_ids)
        if missing:
            raise ValueError(f"executor is missing required scientific tools: {sorted(missing)}")

        self._executor = executor
        self._store = artifact_store
        self._basal_id = basal_artifact_id
        self._candidates = candidates
        self._state_candidates = state_candidates
        self._session_id = session_id
        self._cost_per_call = float(cost_per_tool_call)

    def _call(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        *,
        context: ExecutionContext,
    ) -> tuple[dict[str, Any], ToolResponse]:
        request = ToolRequest(
            call_id=f"{tool_id}-{uuid.uuid4().hex}",
            tool_id=tool_id,
            arguments=arguments,
            source="state-evolution-runner",
        )
        response = self._executor.execute(request, context)
        if response.exit_code != 0:
            code = "tool_failure"
            try:
                error = json.loads(response.stderr).get("error", {})
                if isinstance(error.get("code"), str):
                    code = error["code"]
            except (json.JSONDecodeError, AttributeError):
                pass
            raise ScientificToolExecutionError(tool_id, code)
        try:
            body = json.loads(response.stdout)
        except json.JSONDecodeError as exc:
            raise ScientificToolExecutionError(tool_id, "invalid_response") from exc
        if not isinstance(body, dict) or not response.artifacts:
            raise ScientificToolExecutionError(tool_id, "missing_artifact")
        return body, response

    def _proposal_ranking_artifact(
        self,
        strategy: RankingStrategy,
        *,
        analysis_artifact_id: str,
        context: ExecutionContext,
    ) -> str:
        payload = {
            "schema_version": 1,
            "kind": "proposal_ranking",
            "revision": "apollo-bio-proposal-ranking-v1",
            "provenance": {
                "source": "apollo-bio",
                "tool_id": "strategy_to_hit_rank",
                "session_id": context.session_id,
                "branch_id": context.branch_id,
                "input_artifact_ids": [analysis_artifact_id],
                "strategy_id": strategy.strategy_id,
                "parent_strategy_id": strategy.parent_id,
                "strategy_revision": strategy.revision,
            },
            "data": {"ranking": list(strategy.ranking)},
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        artifact = self._store.put(
            encoded,
            type_=_RANKING_TYPE,
            created_by="apollo-bio:strategy-to-hit-rank",
            provenance=ProvenanceRef(
                id=f"strategy:{strategy.strategy_id}",
                version=str(strategy.revision),
            ),
        )
        ref = self._store.ref(artifact)
        self._executor.grant_artifact(ref)
        return ref.id

    def evaluate(self, strategy: RankingStrategy) -> RevisionEvaluation:
        if set(strategy.ranking) != set(self._candidates) or len(strategy.ranking) != len(
            self._candidates
        ):
            raise ValueError("strategy must rank the complete frozen candidate set")
        context = ExecutionContext(
            session_id=self._session_id,
            branch_id=f"strategy-{strategy.strategy_id}",
            actor="scientific-evaluator",
            mode="sandboxed-validation",
        )
        predicted_body, predicted = self._call(
            "state_predict",
            {
                "basal_artifact_id": self._basal_id,
                # STATE evidence covers the frozen scientific candidates. The
                # proposal order is evaluated separately and must not alter
                # model batching semantics or evidence identity.
                "candidate_ids": list(self._state_candidates),
            },
            context=context,
        )
        predicted_id = predicted_body.get("artifact", {}).get("id")
        if not isinstance(predicted_id, str):
            raise ScientificToolExecutionError("state_predict", "missing_artifact_identity")

        analysis_body, analyzed = self._call(
            "response_analyze",
            {"response_artifact_id": predicted_id},
            context=context,
        )
        analysis_id = analysis_body.get("artifact", {}).get("id")
        if not isinstance(analysis_id, str):
            raise ScientificToolExecutionError("response_analyze", "missing_artifact_identity")

        ranking_id = self._proposal_ranking_artifact(
            strategy, analysis_artifact_id=analysis_id, context=context
        )
        validation_body, validated = self._call(
            "benchmark_validate",
            {"ranking_artifact_id": ranking_id},
            context=context,
        )
        result = validation_body.get("result")
        if not isinstance(result, dict) or result.get("sandboxed") is not True:
            raise ScientificToolExecutionError("benchmark_validate", "invalid_aggregate")
        try:
            recall_at_budget = float(result["recall_at_budget"])
            recall_at_fdr = float(result["recall_at_fdr"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ScientificToolExecutionError("benchmark_validate", "invalid_aggregate") from exc

        # These references form a durable chain:
        # STATE response -> response analysis -> proposal ranking -> validation.
        evidence_refs = (
            predicted.artifacts[0].id,
            analyzed.artifacts[0].id,
            validated.artifacts[0].id,
        )
        return RevisionEvaluation(
            recall_at_budget=recall_at_budget,
            recall_at_fdr=recall_at_fdr,
            cost=3.0 * self._cost_per_call,
            ranking_ref=ranking_id,
            state_evidence_refs=evidence_refs,
            sandboxed=True,
        )


__all__ = ["ScientificToolExecutionError", "StateScientificToolClient"]
