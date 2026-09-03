from __future__ import annotations

import pytest

from alphahebe.control import (
    ArtifactVersion,
    ExecutionEvidence,
    PromptCandidateProposal,
    PromptOptimizationController,
    PromptPatch,
    RolePromptTarget,
    text_digest,
)

_TARGET = RolePromptTarget("solver")
_INCUMBENT = ArtifactVersion("v1", None, "artifact://v1", "digest-v1")
_CANDIDATE = ArtifactVersion("v2", "v1", "artifact://v2", "digest-v2")


class _Operator:
    target = _TARGET

    def propose(self, incumbent_text: str) -> PromptCandidateProposal:
        assert incumbent_text == "seed"
        return PromptCandidateProposal(
            PromptPatch(_TARGET, text_digest(incumbent_text), "candidate", "gepa"),
            {"calls": {"task": 2}},
        )


class _Adapter:
    def __init__(self, scores: dict[str, float | Exception]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, str]] = []

    def read_prompt(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str:
        assert target == _TARGET
        if version == _INCUMBENT:
            return "seed"
        if version.version_id == _CANDIDATE.version_id:
            return "candidate"
        raise AssertionError(f"unexpected version: {version}")

    def materialize(
        self,
        parent: ArtifactVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ArtifactVersion:
        assert parent == _INCUMBENT
        assert patch.after_text == "candidate"
        assert candidate_id == "candidate"
        return _CANDIDATE

    def collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        self.calls.append((version.version_id, candidate_id))
        value = self.scores[candidate_id]
        if isinstance(value, Exception):
            raise value
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=version.artifact_digest,
            score=value,
        )


def _run(adapter: _Adapter, collector: _Adapter | None = None):  # noqa: ANN202
    return PromptOptimizationController(
        _Operator(),
        adapter,
        promotion_collector=collector or adapter,
    ).run(_INCUMBENT)


def test_promotes_only_a_strictly_better_candidate_version() -> None:
    adapter = _Adapter({"incumbent": 0.4, "candidate": 0.6})

    result = _run(adapter)

    assert result.promoted is True
    assert result.selected_version == _CANDIDATE
    assert result.reason == "higher_promotion_score"
    assert result.to_record()["interface_version"] == "alphahebe.prompt-control.v3"
    assert adapter.calls == [("v1", "incumbent"), ("v2", "candidate")]


def test_promotion_uses_the_explicit_collector_not_the_artifact_adapter() -> None:
    adapter = _Adapter({})
    evaluator = _Adapter({"incumbent": 0.4, "candidate": 0.6})

    result = _run(adapter, evaluator)

    assert result.promoted is True
    assert adapter.calls == []
    assert evaluator.calls == [("v1", "incumbent"), ("v2", "candidate")]


def test_tie_keeps_incumbent_version() -> None:
    result = _run(_Adapter({"incumbent": 0.6, "candidate": 0.6}))

    assert result.promoted is False
    assert result.selected_version == _INCUMBENT
    assert result.reason == "tie"


def test_mismatched_promotion_evaluators_cannot_promote() -> None:
    class MismatchedEvaluator(_Adapter):
        def collect(
            self,
            version: ArtifactVersion,
            candidate_id: str,
        ) -> ExecutionEvidence:
            evidence = super().collect(version, candidate_id)
            return ExecutionEvidence(
                candidate_id=evidence.candidate_id,
                status=evidence.status,
                artifact_digest=evidence.artifact_digest,
                evaluator_digest=f"evaluator-{candidate_id}",
                score=evidence.score,
            )

    result = _run(MismatchedEvaluator({"incumbent": 0.4, "candidate": 0.9}))

    assert result.promoted is False
    assert result.selected_version == _INCUMBENT
    assert result.reason == "evaluator_mismatch"


def test_identical_workflow_cannot_be_promoted_by_score_noise() -> None:
    class SameWorkflowAdapter(_Adapter):
        def materialize(
            self,
            parent: ArtifactVersion,
            patch: PromptPatch,
            candidate_id: str,
        ) -> ArtifactVersion:
            assert parent == _INCUMBENT
            assert patch.after_text == "candidate"
            assert candidate_id == "candidate"
            return ArtifactVersion("v2", "v1", "artifact://v2", "digest-v1")

    result = _run(SameWorkflowAdapter({"incumbent": 0.1, "candidate": 0.9}))

    assert result.promoted is False
    assert result.selected_version == _INCUMBENT
    assert result.reason == "no_change"


def test_candidate_failure_is_recorded_and_rolls_back() -> None:
    result = _run(_Adapter({"incumbent": 0.6, "candidate": RuntimeError("server down")}))

    assert result.promoted is False
    assert result.reason == "candidate_failed"
    assert result.candidate.status == "failed"
    assert result.candidate.error == "RuntimeError: server down"


def test_incumbent_failure_means_insufficient_evidence() -> None:
    result = _run(_Adapter({"incumbent": RuntimeError("missing"), "candidate": 0.9}))

    assert result.promoted is False
    assert result.reason == "insufficient_evidence"


def test_materialized_prompt_must_match_the_proposal() -> None:
    class CorruptAdapter(_Adapter):
        def read_prompt(
            self,
            version: ArtifactVersion,
            target: RolePromptTarget,
        ) -> str:
            if version == _CANDIDATE:
                return "different text"
            return super().read_prompt(version, target)

    adapter = CorruptAdapter({})

    with pytest.raises(ValueError, match="does not contain the proposed text"):
        _run(adapter)

    assert adapter.calls == []


@pytest.mark.parametrize("malformed", ["candidate_id", "artifact_digest"])
def test_malformed_promotion_evidence_fails_closed(malformed: str) -> None:
    class MalformedCollector(_Adapter):
        def collect(
            self,
            version: ArtifactVersion,
            candidate_id: str,
        ) -> ExecutionEvidence:
            if candidate_id == "incumbent":
                return super().collect(version, candidate_id)
            return ExecutionEvidence(
                "wrong-candidate" if malformed == "candidate_id" else candidate_id,
                "complete",
                artifact_digest=(
                    "wrong-digest" if malformed == "artifact_digest" else version.artifact_digest
                ),
                score=0.9,
            )

    result = _run(
        _Adapter({}),
        MalformedCollector({"incumbent": 0.4}),
    )

    assert result.promoted is False
    assert result.reason == "candidate_failed"
    assert result.candidate.status == "failed"
    assert result.candidate.candidate_id == "candidate"
    assert result.candidate.artifact_digest == _CANDIDATE.artifact_digest
