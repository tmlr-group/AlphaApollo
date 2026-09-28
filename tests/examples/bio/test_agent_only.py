"""Agent-only completion is a validated solution, not a fixed count of tool turns."""

import json

import pytest

from alphaapollo.reasoning.runtime.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from examples.bio import run_agent_only as runner


def config(tmp_path, **overrides):
    return runner.AgentOnlyConfig.model_validate(
        {
            "model": "test-model",
            "reasoning_effort": "high",
            "timeout_s": 60.0,
            "candidates": ["G1", "G2"],
            "public_evidence": {"note": "public data"},
            "output_directory": str(tmp_path / "output"),
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("rounds", 3),
        ("tools", ["state_predict"]),
        ("tools", ["benchmark_validate"]),
    ],
)
def test_agent_only_rejects_round_count_and_state_or_evaluator(tmp_path, field, value):
    with pytest.raises(ValueError):
        config(tmp_path, **{field: value})


@pytest.mark.parametrize("valid", [True, False])
def test_only_valid_solution_finishes_the_episode(tmp_path, monkeypatch, valid):
    calls = []
    proposal = {"ranking": ["G2", "G1"], "rationale": "public evidence"}
    answer = json.dumps({"solution": proposal} if valid else proposal)

    class Session(FakeExternalSession):
        def run(self, task, *, workspace):
            calls.append(task)
            return super().run(task, workspace=workspace)

    runtime = ExternalAgentRuntime(
        lambda: Session(answer=answer),
        agent="fake",
        model="test-model",
        workspace_root=tmp_path,
    )
    monkeypatch.setattr(runner, "build_bio_external_agent_runtime", lambda **_: runtime)
    configured = config(tmp_path)
    if valid:
        result = runner.run(configured, source=tmp_path / "config.yaml")
        assert json.loads(result.read_text())["solution"]["ranking"] == ["G2", "G1"]
    else:
        with pytest.raises(ValueError, match="invalid schema"):
            runner.run(configured, source=tmp_path / "config.yaml")
        assert not (tmp_path / "output" / "solution.json").exists()
    assert len(calls) == 1
    assert calls[0].tools == ()
    assert "no fixed reasoning-round" in calls[0].prompt


def test_timeout_does_not_publish_solution(tmp_path, monkeypatch):
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer='{"solution":{"ranking":["G1","G2"],"rationale":"done"}}',
            termination_reason="timeout",
        ),
        agent="fake",
        model="test-model",
        workspace_root=tmp_path,
    )
    monkeypatch.setattr(runner, "build_bio_external_agent_runtime", lambda **_: runtime)
    with pytest.raises(RuntimeError, match="did not complete"):
        runner.run(config(tmp_path), source=tmp_path / "config.yaml")
    assert not (tmp_path / "output" / "solution.json").exists()


@pytest.mark.parametrize("validate_only", [False, True])
@pytest.mark.parametrize(
    "overrides", [{"model": " "}, {"reasoning_effort": " "}, {"provider": "deepseek"}]
)
def test_preflight_rejects_invalid_session_before_writes(tmp_path, validate_only, overrides):
    with pytest.raises(ValueError):
        runner.run(
            config(tmp_path, **overrides),
            source=tmp_path / "config.yaml",
            validate_only=validate_only,
        )
    assert not (tmp_path / "output").exists()


def test_pi_provider_reaches_runtime(tmp_path, monkeypatch):
    captured = {}
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer='{"solution":{"ranking":["G2","G1"],"rationale":"evidence"}}'
        ),
        agent="pi",
        model="deepseek-flash",
        workspace_root=tmp_path / "workspaces",
    )

    def build(**kwargs):
        captured.update(kwargs)
        return runtime

    monkeypatch.setattr(runner, "build_bio_external_agent_runtime", build)
    runner.run(
        config(tmp_path, agent="pi", provider="deepseek", model="deepseek-flash"),
        source=tmp_path / "config.yaml",
    )
    assert captured["agent"] == "pi"
    assert captured["session_options"]["provider"] == "deepseek"
