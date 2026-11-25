"""Agent-only completion is a validated solution, not a fixed count of tool turns."""

import json
import os
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime
from examples.bio import run_agent_only as runner
from examples.bio.agent import _external_session_options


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


@pytest.mark.parametrize("explicit_profile", [False, True])
def test_agent_only_routes_native_pi_to_the_qualified_provider(
    tmp_path, monkeypatch, explicit_profile
):
    model = "qwen-gateway/qwen3.8-27b-fp8"
    defaults = Path(runner.__file__).with_name("configs")
    original_agent_dir = str(tmp_path / "ambient-agent")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", original_agent_dir)
    profile_fields = {}
    if explicit_profile:
        profile_fields = {
            "pi_settings": str(defaults / "pi_qwen_settings.json"),
            "pi_models": str(defaults / "pi_qwen_models.json"),
        }
        monkeypatch.setenv("BIO_PI_BASE_URL", "https://fixture.invalid/v1")
        monkeypatch.setenv("POOL_API_KEY", "fixture-token")
    prepared = config(tmp_path, agent="pi", model=model, reasoning_effort="off", **profile_fields)
    captured = {}

    def make_runtime(**kwargs):
        captured.update(kwargs)
        if explicit_profile:
            path = Path(kwargs["session_options"]["env"]["PI_CODING_AGENT_DIR"])
            provider = json.loads((path / "models.json").read_text())["providers"]["qwen-gateway"]
            assert provider["baseUrl"] == "https://fixture.invalid/v1"
            assert provider["apiKey"] == "$POOL_API_KEY"
            assert (path / "settings.json").is_file()
            captured["agent_dir"] = path
        return ExternalAgentRuntime(
            lambda: FakeExternalSession(
                answer='{"solution":{"ranking":["G1","G2"],"rationale":"fixture"}}'
            ),
            agent="fake",
            model=model,
            workspace_root=tmp_path,
        )

    monkeypatch.setattr(runner, "build_bio_external_agent_runtime", make_runtime)
    assert runner.run(prepared, source=tmp_path / "config.yaml").is_file()
    assert captured["agent"] == "pi"
    options = _external_session_options(
        agent=captured["agent"],
        model=captured["model"],
        bridge=captured["bridge"],
        supplied=captured["session_options"],
    )
    assert options["model"] == model
    assert options["provider"] == "qwen-gateway"
    assert options["thinking"] == "off"
    assert os.environ["PI_CODING_AGENT_DIR"] == original_agent_dir
    if explicit_profile:
        assert not captured["agent_dir"].exists()
        provenance = (tmp_path / "output/pi-profile.json").read_text()
        assert json.loads(provenance)["provider"] == "qwen-gateway"
        assert "fixture-token" not in provenance and "$POOL_API_KEY" not in provenance
    else:
        assert "env" not in options
    with pytest.raises(ValueError, match="provider/model"):
        config(tmp_path, agent="pi", model="qwen3.8-27b-fp8")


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
    assert "Submit when further investigation is unlikely" in calls[0].prompt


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
