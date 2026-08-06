from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from alphaapollo.common.environment import (
    EnvironmentCaptureKind,
    EnvironmentTrajectoryReader,
)
from alphaapollo.common.generation import GenerationCandidate, GenerationResponse
from alphaapollo.learning.text_opt.budget import Budget, Meter, MeteredTaskSampler
from alphaapollo.learning.text_opt.optimizers.gepa import _score_one as _gepa_score_one
from alphaapollo.learning.text_opt.sampling import UnscorableTaskSample
from alphaapollo.reasoning.runtimes import (
    AgentResult,
    AgentTask,
    AgentTurn,
    AlphaApolloAgentRuntime,
    TokenUsage,
    ToolExchange,
)
from alphaapollo.reasoning.session import build_store
from alphaapollo.schema import ArtifactRef
from alphaapollo.workflows.text_opt import (
    RuntimeTaskSampler,
    _append_event,
    _build_backend,
    _build_task_sampler,
    _capturing_text_environment,
    aime_score_fn,
)


class _Runtime:
    def __init__(self, result: AgentResult, seen: list[AgentTask]) -> None:
        self._result = result
        self._seen = seen

    def run(self, task: AgentTask) -> AgentResult:
        self._seen.append(task)
        return self._result


def _result(reason: str = "final") -> AgentResult:
    usage = TokenUsage(prompt_tokens=3, completion_tokens=4)
    turn = AgentTurn(
        index=0,
        model_input=(
            {"role": "system", "content": "candidate prompt"},
            {"role": "user", "content": "public problem"},
        ),
        model_output="work \\boxed{7}",
        tool=ToolExchange(
            request={"tool": "python_code", "code": "print(7)"},
            response={"stdout": "7\n", "exit_code": 0},
            ok=True,
        ),
        usage=usage,
        finish_reason="stop" if reason == "final" else "length",
    )
    return AgentResult(
        final_text=turn.model_output,
        turns=(turn,),
        termination_reason=reason,
        usage=usage,
    )


def test_runtime_sampler_persists_and_reads_clean_result(tmp_path: Path) -> None:
    seen: list[AgentTask] = []
    sampler = RuntimeTaskSampler(
        runtime_factory=lambda _session_id, _store, _timeout_s: _Runtime(_result(), seen),
        trajectory_root=tmp_path,
    )

    sample = sampler.sample("candidate prompt", "public problem")

    assert sample.completion == "work \\boxed{7}"
    assert sample.runtime_result.usage.total_tokens == 7
    assert sample.tool_exchanges[0]["response"]["stdout"] == "7\n"
    assert Path(sample.trajectory_location).is_file()
    assert seen[0].system == "candidate prompt"
    assert seen[0].prompt == "public problem"
    assert "gold" not in seen[0].metadata

    path = Path(sample.trajectory_location)
    store = build_store(path, path.parent / "artifacts")
    try:
        events = store.read_events()
        interactions = [
            event for event in events if event.payload.get("capture_kind") == "model_interaction"
        ]
        assert len(interactions) == 1
        blob = store.get_blob(interactions[0].artifact_refs[0])
        payload = json.loads(blob)
        assert payload["model_output"] == "work \\boxed{7}"
        assert payload["tool"]["response"]["stdout"] == "7\n"
        assert "hidden-gold" not in blob.decode("utf-8")
    finally:
        store.close()


def test_runtime_sampler_rejects_final_text_not_bound_to_persisted_turn(
    tmp_path: Path,
) -> None:
    original = _result()
    result = AgentResult(
        final_text="different",
        turns=original.turns,
        termination_reason=original.termination_reason,
        usage=original.usage,
    )
    sampler = RuntimeTaskSampler(
        runtime_factory=lambda _session_id, _store, _timeout_s: _Runtime(result, []),
        trajectory_root=tmp_path,
    )

    with pytest.raises(UnscorableTaskSample, match="incomplete_trajectory"):
        sampler.sample("candidate prompt", "public problem")


def test_runtime_failure_preserves_exception_and_exposes_trajectory(tmp_path: Path) -> None:
    class FailingRuntime:
        def run(self, task):  # noqa: ARG002
            raise RuntimeError("endpoint failed")

    sampler = RuntimeTaskSampler(
        runtime_factory=lambda _session_id, _store, _timeout_s: FailingRuntime(),
        trajectory_root=tmp_path,
    )

    with pytest.raises(RuntimeError, match="endpoint failed") as captured:
        sampler.sample("candidate prompt", "public problem")

    location = Path(captured.value.trajectory_location)
    assert location.is_file()
    store = build_store(location, location.parent / "artifacts")
    try:
        events = store.read_events()
        assert any(event.payload.get("capture_kind") == "runtime_failure" for event in events)
    finally:
        store.close()


def test_runtime_sampler_uses_readable_environment_capture_contract(tmp_path: Path) -> None:
    class Backend:
        def generate(self, request):  # noqa: ARG002
            return GenerationResponse(
                candidates=(
                    GenerationCandidate(
                        content="reasoning \\boxed{7}",
                        finish_reason="stop",
                    ),
                ),
                usage={"prompt_tokens": 5, "completion_tokens": 6},
            )

    def runtime_factory(session_id, store, _timeout_s):
        return AlphaApolloAgentRuntime(
            Backend(),
            model="fake",
            env_factory=lambda round_index=0: _capturing_text_environment(
                store=store,
                session_id=session_id,
                branch_id="text-opt",
                round_index=round_index,
            ),
            temperature=0.0,
            max_tokens=100,
            max_turns=1,
        )

    sample = RuntimeTaskSampler(
        runtime_factory=runtime_factory,
        trajectory_root=tmp_path,
    ).sample("candidate prompt", "public problem")

    path = Path(sample.trajectory_location)
    store = build_store(path, path.parent / "artifacts")
    try:
        session_id = store.read_events()[0].session_id
        view = EnvironmentTrajectoryReader(store).read_session(
            session_id,
            exclude_contaminated=True,
        )
        assert view.records_of(EnvironmentCaptureKind.MODEL_INPUT)
        assert view.records_of(EnvironmentCaptureKind.MODEL_OUTPUT)
        assert view.records_of(EnvironmentCaptureKind.FINAL_OUTPUT)
        assert all(not record.contamination_flags for record in view.records)
        assert "hidden-gold" not in json.dumps(view.export_json())
    finally:
        store.close()


@pytest.mark.parametrize("reason", ["truncated", "max_turns", "stopped_content_filter"])
def test_runtime_sampler_rejects_unclean_result_after_persisting(
    tmp_path: Path,
    reason: str,
) -> None:
    sampler = RuntimeTaskSampler(
        runtime_factory=lambda _session_id, _store, _timeout_s: _Runtime(_result(reason), []),
        trajectory_root=tmp_path,
    )

    with pytest.raises(UnscorableTaskSample, match=reason) as captured:
        sampler.sample("candidate prompt", "public problem")

    assert Path(captured.value.trajectory_location).is_file()


def test_final_contaminated_trajectory_is_rejected_before_scoring(tmp_path: Path) -> None:
    score_calls = 0

    def runtime_factory(session_id, store, _timeout_s):
        contaminated = store.put_blob(
            b"sanitized-but-ineligible",
            type_="text/plain",
            created_by="test.contaminated",
            contamination_flags=["benchmark_seen"],
        )
        _append_event(
            store,
            session_id=session_id,
            branch_id="text-opt",
            payload={"capture_kind": "test_contaminated_artifact"},
            artifacts=[contaminated],
        )
        return _Runtime(_result("final"), [])

    sampler = RuntimeTaskSampler(
        runtime_factory=runtime_factory,
        trajectory_root=tmp_path,
    )

    def score_fn(inst, completion):  # noqa: ARG001
        nonlocal score_calls
        score_calls += 1
        return 1.0, "unexpected"

    meter = Meter(Budget(task_calls=1, verify_calls=1, wall_time_s=1e9))
    score, evidence = _gepa_score_one(
        candidate="candidate prompt",
        inst={"problem": "public problem", "gold": 7},
        task=MeteredTaskSampler(sampler, meter),
        score_fn=score_fn,
        meter=meter,
    )

    assert score == 0.0
    assert evidence["Feedback"].startswith("SAMPLE-INVALID: contaminated_trajectory")
    assert Path(evidence["trajectory_location"]).is_file()
    assert score_calls == 0
    assert meter.counts["verify"] == 0


def test_final_trajectory_with_unavailable_interaction_artifact_is_rejected_before_scoring(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import alphaapollo.workflows.text_opt as workflow

    score_calls = 0

    def persist_without_artifact(store, *, session_id, branch_id, result):
        missing_ref = ArtifactRef(
            id="0" * 64,
            location="00/" + "0" * 64,
            hash="0" * 64,
            type="application/vnd.alphaapollo.model-interaction+json",
            created_by="test",
        )
        _append_event(
            store,
            session_id=session_id,
            branch_id=branch_id,
            payload={
                "capture_kind": "model_interaction",
                "turn": 0,
                "interaction_ref": missing_ref.model_dump(mode="json"),
            },
            artifacts=[missing_ref],
        )
        _append_event(
            store,
            session_id=session_id,
            branch_id=branch_id,
            payload={
                "capture_kind": "runtime_result",
                "termination_reason": result.termination_reason,
                "turns": len(result.turns),
            },
        )

    monkeypatch.setattr(workflow, "_persist_result", persist_without_artifact)
    sampler = RuntimeTaskSampler(
        runtime_factory=lambda _session_id, _store, _timeout_s: _Runtime(_result(), []),
        trajectory_root=tmp_path,
    )

    def score_fn(inst, completion):  # noqa: ARG001
        nonlocal score_calls
        score_calls += 1
        return 1.0, "unexpected"

    meter = Meter(Budget(task_calls=1, verify_calls=1, wall_time_s=1e9))
    score, evidence = _gepa_score_one(
        candidate="candidate prompt",
        inst={"problem": "public problem", "gold": 7},
        task=MeteredTaskSampler(sampler, meter),
        score_fn=score_fn,
        meter=meter,
    )

    assert score == 0.0
    assert evidence["Feedback"].startswith("SAMPLE-INVALID: incomplete_trajectory")
    assert score_calls == 0
    assert meter.counts["verify"] == 0


def test_production_task_sampler_caps_transport_timeout_by_remaining_budget(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import alphaapollo.workflows.text_opt as workflow

    constructed_timeouts: list[float | None] = []

    class Backend:
        def generate(self, request):  # noqa: ARG002
            return GenerationResponse(
                candidates=(
                    GenerationCandidate(content="reasoning \\boxed{7}", finish_reason="stop"),
                ),
                usage={"prompt_tokens": 5, "completion_tokens": 6},
            )

    def fake_build_backend(spec, *, timeout_s=None):  # noqa: ARG001
        constructed_timeouts.append(timeout_s)
        return Backend()

    monkeypatch.setattr(workflow, "_build_backend", fake_build_backend)
    sampler = _build_task_sampler(
        {
            "base_url": "http://localhost:1/v1",
            "model": "task-model",
            "request_timeout_s": 7200,
        },
        max_tokens=100,
        trajectory_root=tmp_path,
    )
    meter = Meter(Budget(task_calls=1, wall_time_s=12.0), now=lambda: 5.0)

    sample = MeteredTaskSampler(sampler, meter).sample("candidate prompt", "public problem")

    assert sample.completion.endswith("\\boxed{7}")
    assert constructed_timeouts == [pytest.approx(12.0)]


def test_production_backend_disables_retries_and_caps_configured_timeout(
    monkeypatch,
) -> None:
    import alphaapollo.workflows.text_opt as workflow

    constructed: list[dict] = []

    class Backend:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

    monkeypatch.setattr(workflow, "OpenAICompatibleBackend", Backend)

    backend = _build_backend(
        {
            "base_url": "http://localhost:1/v1",
            "api_key": "secret",
            "request_timeout_s": 7200,
        },
        timeout_s=12.0,
    )

    assert isinstance(backend, Backend)
    assert constructed == [
        {
            "base_url": "http://localhost:1/v1",
            "api_key": "secret",
            "max_retries": 0,
            "timeout": 12.0,
        }
    ]


@pytest.mark.parametrize("value", [True, "30", 0, -1, float("inf"), float("nan")])
def test_production_backend_rejects_invalid_request_timeout(value) -> None:
    with pytest.raises(ValueError, match="request_timeout_s"):
        _build_backend(
            {
                "base_url": "http://localhost:1/v1",
                "request_timeout_s": value,
            }
        )


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"enable_thinking": "false"}, "enable_thinking"),
        ({"temperature": True}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"enable_thnking": False}, "unknown"),
        ({"model_source": 27}, "model_source"),
    ],
)
def test_production_endpoint_rejects_coerced_values(spec, message) -> None:
    import alphaapollo.workflows.text_opt as workflow

    endpoint = {"base_url": "http://localhost:1/v1", "model": "model", **spec}
    with pytest.raises((TypeError, ValueError), match=message):
        workflow._validate_endpoint(endpoint, name="endpoint")


def test_workflow_rejects_empty_reflection_endpoint(tmp_path) -> None:
    import alphaapollo.workflows.text_opt as workflow

    config = {
        "alphaapollo": {
            "learning": {
                "text_opt": {
                    "seed_text": "seed",
                    "steps": 0,
                    "endpoint": {
                        "base_url": "http://localhost:1/v1",
                        "model": "model",
                    },
                    "reflection_endpoint": {},
                    "data": {"train": [], "val": []},
                }
            }
        }
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="reflection_endpoint.base_url"):
        workflow.main_entry(str(path), workdir=tmp_path / "run")


INST = {"problem": "Compute 31 * 4.", "gold": 124}


def test_aime_score_accepts_correct_boxed_answer_without_leaking_gold() -> None:
    score, feedback = aime_score_fn(INST, "The answer is \\boxed{124}.")

    assert score == 1.0
    assert "124" not in feedback


def test_aime_score_distinguishes_wrong_and_invalid_outputs() -> None:
    wrong_score, wrong_feedback = aime_score_fn(INST, "The answer is \\boxed{125}.")
    invalid_score, invalid_feedback = aime_score_fn(INST, "I think it is one hundred twenty four.")

    assert wrong_score == invalid_score == 0.0
    assert "WRONG" in wrong_feedback
    assert "FORMAT-INVALID" in invalid_feedback


def test_workflow_builds_runtime_and_reflection_from_endpoint_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import alphaapollo.workflows.text_opt as workflow

    constructed: list[dict] = []
    task_sampler = object()
    reflection_llm = object()

    def fake_task(spec, *, max_tokens, trajectory_root):
        constructed.append(
            {
                "kind": "task",
                "spec": dict(spec),
                "max_tokens": max_tokens,
                "trajectory_root": trajectory_root,
            }
        )
        return task_sampler

    def fake_reflection(spec, *, max_tokens):
        constructed.append({"kind": "reflection", "spec": dict(spec), "max_tokens": max_tokens})
        return reflection_llm

    received: dict = {}

    def fake_run(config_path, **kwargs):
        received["config_path"] = config_path
        received.update(kwargs)
        return {"best_text": "optimized"}

    monkeypatch.setattr(workflow, "_build_task_sampler", fake_task)
    monkeypatch.setattr(workflow, "_build_reflection_llm", fake_reflection)
    monkeypatch.setattr(workflow, "run_text_opt", fake_run)
    config = {
        "alphaapollo": {
            "learning": {
                "text_opt": {
                    "optimizer": "textgrad",
                    "seed_preset": "alphaapollo_solver",
                    "budget": {"max_tokens": 32768},
                    "endpoint": {
                        "base_url": "http://localhost:1/v1",
                        "model": "task-model",
                        "request_timeout_s": 7200,
                        "enable_thinking": False,
                    },
                    "reflection_endpoint": {
                        "base_url": "http://localhost:2/v1",
                        "model": "reflection-model",
                        "request_timeout_s": 7200,
                        "enable_thinking": True,
                    },
                    "data": {"train": [], "val": []},
                }
            }
        }
    }
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = workflow.main_entry(str(config_path), workdir=tmp_path / "run")

    assert [item["spec"]["request_timeout_s"] for item in constructed] == [7200, 7200]
    assert [item["spec"]["enable_thinking"] for item in constructed] == [False, True]
    assert all(item["max_tokens"] == 32768 for item in constructed)
    assert received["task_llm"] is task_sampler
    assert received["reflection_llm"] is reflection_llm
    assert received["score_fn"] is aime_score_fn
    assert received["run_identity"]["task_endpoint"]["model"] == "task-model"
    assert "api_key" not in received["run_identity"]["task_endpoint"]
    assert received["seed_preset_resolver"]("alphaapollo_solver")
    assert result["trajectory_root"] == str(tmp_path / "run" / "trajectories")
