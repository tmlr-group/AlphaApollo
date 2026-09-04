from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import pytest

from alphahebe.artifacts import ArtifactMutation
from alphahebe.control import SearchTrialFeedback, TrialBudget
from alphahebe.methods.aflow import AFlowAdapterError, AFlowWorkflowOptimizer
from alphahebe.methods.aflow.contracts import (
    AFlowSearchRecord,
    AFlowSearchResult,
    AFlowTrialResult,
)
from alphahebe.methods.aflow.runtime import AFlowGraphUtils
from alphahebe.methods.aflow.search import run_aflow_search


def test_aflow_method_does_not_depend_on_prompt_search_implementation() -> None:
    method_root = Path("alphahebe/methods/aflow")

    for source in method_root.glob("*.py"):
        assert "alphahebe.search.prompt" not in source.read_text(encoding="utf-8"), source


@dataclass(frozen=True, slots=True)
class _Artifact:
    text: str


class _ArtifactAdapter:
    artifact_name = "FakeArtifact"
    operator_name = "FakeOperator"

    @staticmethod
    def validate_artifact(candidate: _Artifact) -> None:
        if not isinstance(candidate, _Artifact):
            raise TypeError("candidate must be an _Artifact")
        if not candidate.text:
            raise ValueError("candidate text must be non-empty")

    @staticmethod
    def artifact_digest(candidate: _Artifact) -> str:
        _ArtifactAdapter.validate_artifact(candidate)
        return sha256(candidate.text.encode()).hexdigest()

    @staticmethod
    def serialize_artifact(candidate: _Artifact) -> str:
        _ArtifactAdapter.validate_artifact(candidate)
        return json.dumps({"text": candidate.text})

    @staticmethod
    def deserialize_artifact(serialized: str) -> _Artifact:
        raw = json.loads(serialized)
        candidate = _Artifact(raw["text"])
        _ArtifactAdapter.validate_artifact(candidate)
        return candidate

    @staticmethod
    def parse_artifact(
        parent: _Artifact,
        serialized: str,
    ) -> tuple[_Artifact, ArtifactMutation]:
        candidate = _ArtifactAdapter.deserialize_artifact(serialized)
        if candidate == parent:
            raise ValueError("candidate must change")
        return candidate, ArtifactMutation("text", ("text",))

    @staticmethod
    def operator_description() -> str:
        return "FakeOperator: return one complete fake artifact."

    @staticmethod
    def proposal_instructions() -> str:
        return "Return the artifact as JSON."


class _UpstreamGraphUtils:
    @staticmethod
    def create_graph_optimize_prompt(*_args: object) -> str:
        return "upstream prompt"


class _LLM:
    def propose(self, messages):  # noqa: ANN001, ANN201
        raise AssertionError(f"stubbed search must not call the model: {messages}")


class _Trials:
    def __init__(self) -> None:
        self.trials_used = 0

    def run(self, candidate: _Artifact, *, candidate_id: str) -> SearchTrialFeedback:
        self.trials_used += 1
        return SearchTrialFeedback(
            candidate_id=candidate_id,
            artifact_digest=_ArtifactAdapter.artifact_digest(candidate),
            score=float(len(candidate.text)),
        )


@pytest.mark.parametrize("artifact_name", ["../escape", "nested/name", "", "."])
def test_search_rejects_unsafe_artifact_names_before_loading_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_name: str,
) -> None:
    class UnsafeAdapter(_ArtifactAdapter):
        pass

    UnsafeAdapter.artifact_name = artifact_name
    monkeypatch.setattr(
        "alphahebe.methods.aflow.search.load_upstream_aflow",
        lambda _root: pytest.fail("upstream must not load for an unsafe artifact name"),
    )

    with pytest.raises(ValueError, match="safe path component"):
        run_aflow_search(
            _Artifact("seed"),
            lambda _candidate, _candidate_id: pytest.fail("trial must not run"),
            artifact_adapter=UnsafeAdapter(),
            aflow_root=tmp_path / "aflow",
            optimizer_llm=_LLM(),
            workspace=tmp_path / "workspace",
            rounds=1,
        )


@pytest.mark.parametrize(
    ("score", "avg_cost", "total_cost"),
    [(0.8, 0.1, 0.2), (0, 0, 0)],
)
def test_evaluation_is_finite_and_cost_bearing(
    score: float,
    avg_cost: float,
    total_cost: float,
) -> None:
    evaluation = AFlowTrialResult("trial-000001-label", "label", score, avg_cost, total_cost)

    assert asdict(evaluation) == {
        "candidate_id": "trial-000001-label",
        "proposal_label": "label",
        "score": score,
        "avg_cost": avg_cost,
        "total_cost": total_cost,
    }


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("trial-1", "label", float("nan"), 0, 0), "score"),
        (("trial-1", "label", 1, -1, 0), "avg_cost"),
    ],
)
def test_evaluation_rejects_invalid_measurements(args, message: str) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match=message):
        AFlowTrialResult(*args)


def test_graph_utils_round_trips_a_non_alphaapollo_artifact(tmp_path: Path) -> None:
    adapter = _ArtifactAdapter()
    incumbent = _Artifact("seed")
    graph_utils = AFlowGraphUtils(tmp_path, incumbent, _UpstreamGraphUtils(), adapter)

    graph_utils.bootstrap(1)
    prompt, serialized = graph_utils.read_graph_files(1, graph_utils.workflows_path)
    round_two = graph_utils.create_round_directory(graph_utils.workflows_path, 2)
    graph_utils.write_graph_files(
        round_two,
        {
            "modification": "improve text",
            "graph": adapter.serialize_artifact(_Artifact("better")),
            "prompt": prompt,
        },
        2,
        "FakeArtifact",
    )

    assert json.loads(serialized) == {"text": "seed"}
    assert graph_utils.load_graph(2, graph_utils.workflows_path) == _Artifact("better")
    assert (Path(round_two) / "artifact.txt").is_file()
    assert json.loads((Path(round_two) / "change.json").read_text()) == {
        "kind": "text",
        "paths": ["text"],
    }


def test_graph_utils_refuses_to_overwrite_a_nonempty_artifact_workspace(
    tmp_path: Path,
) -> None:
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    sentinel = occupied / "notes.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    graph_utils = AFlowGraphUtils(
        occupied,
        _Artifact("seed"),
        _UpstreamGraphUtils(),
        _ArtifactAdapter(),
    )

    with pytest.raises(AFlowAdapterError, match="artifact workspace is not empty"):
        graph_utils.bootstrap(1)

    assert sentinel.read_text(encoding="utf-8") == "keep me"
    assert not graph_utils.workflows_path.exists()


def test_optimizer_uses_a_provider_neutral_artifact_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ArtifactAdapter()
    incumbent = _Artifact("seed")
    candidate = _Artifact("better")

    def fake_search(config, evaluator, **_kwargs):  # noqa: ANN001, ANN202
        incumbent_trial = evaluator(config, "incumbent-trial")
        candidate_trial = evaluator(candidate, "candidate-trial")
        return AFlowSearchResult(
            upstream_digest="a" * 64,
            initial_score=incumbent_trial.score,
            best_score=candidate_trial.score,
            best_candidate=candidate,
            records=(
                AFlowSearchRecord(
                    1,
                    None,
                    None,
                    adapter.artifact_digest(incumbent),
                    "Initial FakeArtifact",
                    None,
                    (incumbent_trial.candidate_id,),
                    (incumbent_trial.score,),
                    0.0,
                    0.0,
                    True,
                ),
                AFlowSearchRecord(
                    2,
                    1,
                    adapter.artifact_digest(incumbent),
                    adapter.artifact_digest(candidate),
                    "Improve text",
                    ArtifactMutation("text", ("text",)),
                    (candidate_trial.candidate_id,),
                    (candidate_trial.score,),
                    0.0,
                    0.0,
                    True,
                ),
            ),
            workspace=tmp_path / "search" / "FakeArtifact" / "workflows",
        )

    monkeypatch.setattr("alphahebe.methods.aflow.optimizer.run_aflow_search", fake_search)
    optimizer = AFlowWorkflowOptimizer(
        artifact_adapter=adapter,
        aflow_root=tmp_path / "aflow",
        optimizer_llm=_LLM(),
        workspace=tmp_path / "search",
        rounds=1,
        validation_rounds=1,
    )

    proposal = optimizer.optimize(
        incumbent,
        budget=TrialBudget(2),
        run_trial=_Trials(),
    )

    assert proposal.parent_artifact_digest == adapter.artifact_digest(incumbent)
    assert proposal.candidate_config == candidate
    assert proposal.mutation_record["kind"] == "text"
