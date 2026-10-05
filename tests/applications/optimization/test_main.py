from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import alphaapollo.applications.optimization.main as main_module
from alphaapollo.applications.optimization.config import AlphaHebeConfig, EvidenceBinding
from alphaapollo.workflows.config import parse_run_config


def _run_config(tmp_path: Path):  # noqa: ANN202 - local typed fixture
    dataset_path = tmp_path / "output/inputs.jsonl"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text('{"task_id":"one","question":"solve"}\n', encoding="utf-8")
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "circle-packing",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "seed prompt",
                        "tools": [],
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
                "transitions": [],
            },
            "dataset": {
                "path": str(dataset_path),
                "input_key": "question",
                "id_key": "task_id",
            },
            "runtimes": {"solver": {"type": "alphaapollo", "options": {}}},
            "verifiers": {},
            "environment": {"type": "circle_packing", "options": {}},
            "output": {"directory": str(tmp_path / "output/workflow")},
        }
    )


def test_main_composes_the_prompt_optimization_vertical_slice(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "alphahebe.yaml"
    source.write_text("recipe", encoding="utf-8")
    workflow_config = _run_config(tmp_path)
    promotion_config = _run_config(tmp_path)
    config = AlphaHebeConfig(
        source=source,
        search=EvidenceBinding(workflow_config, "public-v1"),
        promotion=EvidenceBinding(promotion_config, "protected-v1"),
        mutable_role="solver",
        output_directory=tmp_path / "output",
        version=2,
    )
    search_inputs = (object(),)
    promotion_inputs = (object(),)
    seed_version = SimpleNamespace(artifact_digest="workflow-digest")
    result = object()
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        main_module,
        "load_prepared_inputs",
        lambda value: search_inputs if value is workflow_config else promotion_inputs,
    )

    class FakeRunner:
        def __init__(self, value):  # noqa: ANN001
            calls["runner"] = value
            self.seed_version = seed_version

    class FakeEvaluator:
        def __init__(self, artifacts, value, **kwargs):  # noqa: ANN001, ANN003
            calls["evaluator"] = (artifacts, value, kwargs)

    class FakeSampler:
        def __init__(self, value, *, role_id, inputs, output_root, evaluator_id, score_result):  # noqa: ANN001
            calls["sampler"] = (
                value,
                role_id,
                inputs,
                output_root,
                evaluator_id,
                score_result,
            )

        def score(self, data_inst, completion):  # noqa: ANN001, ANN201
            raise AssertionError("not called during composition")

    class FakePromptAdapter:
        def __init__(self, workflow):  # noqa: ANN001
            calls["prompt_adapter"] = workflow
            self.seed_version = workflow.seed_version

    class FakeOperator:
        def __init__(self, path, **kwargs):  # noqa: ANN001
            calls["operator"] = (path, kwargs)

    class FakeController:
        def __init__(self, operator, runner, **kwargs):  # noqa: ANN001, ANN003
            calls["controller"] = (operator, runner, kwargs)

        def run(self, version):  # noqa: ANN001, ANN201
            calls["version"] = version
            return result

    monkeypatch.setattr(main_module, "WorkflowArtifactAdapter", FakeRunner)
    monkeypatch.setattr(main_module, "WorkflowEvidenceCollector", FakeEvaluator)
    monkeypatch.setattr(main_module, "PromptArtifactAdapter", FakePromptAdapter)
    monkeypatch.setattr(main_module, "WorkflowPromptSampler", FakeSampler)
    monkeypatch.setattr(main_module, "ConfiguredPromptSearchMethod", FakeOperator)
    monkeypatch.setattr(main_module, "PromptOptimizationController", FakeController)

    assert main_module.main(config, reflection_llm=SimpleNamespace()) is result
    assert calls["runner"] is workflow_config
    assert calls["evaluator"][1] is promotion_config
    assert calls["prompt_adapter"].seed_version is seed_version
    assert calls["sampler"] == (
        workflow_config,
        "solver",
        search_inputs,
        tmp_path / "output/search",
        "public-v1",
        None,
    )
    operator_path, operator_kwargs = calls["operator"]
    assert operator_path == str(source)
    assert operator_kwargs["target"].role_id == "solver"
    assert operator_kwargs["run_identity"]["artifact_digest"] == "workflow-digest"
    assert calls["controller"][2]["promotion_collector"] is not None
    assert calls["evaluator"][2]["inputs"] is promotion_inputs
    assert calls["version"] is seed_version


def test_main_preflights_promotion_inputs_before_constructing_optimization(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "alphahebe.yaml"
    source.write_text("recipe", encoding="utf-8")
    search_config = _run_config(tmp_path)
    promotion_config = _run_config(tmp_path)
    config = AlphaHebeConfig(
        source=source,
        search=EvidenceBinding(search_config, "public-v1"),
        promotion=EvidenceBinding(promotion_config, "protected-v1"),
        mutable_role="solver",
        output_directory=tmp_path / "output",
        version=2,
    )
    loaded: list[object] = []

    def load_inputs(value):  # noqa: ANN001, ANN202
        loaded.append(value)
        if value is promotion_config:
            raise FileNotFoundError("promotion.jsonl")
        return (object(),)

    monkeypatch.setattr(main_module, "load_prepared_inputs", load_inputs)
    monkeypatch.setattr(
        main_module,
        "WorkflowArtifactAdapter",
        lambda _config: (_ for _ in ()).throw(AssertionError("constructed before preflight")),
    )

    with pytest.raises(FileNotFoundError, match="promotion.jsonl"):
        main_module.main(config, reflection_llm=SimpleNamespace())

    assert loaded == [search_config, promotion_config]


def test_cli_builds_reflection_backend_and_persists_result(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    prompt_search = tmp_path / "prompt-search.yaml"
    prompt_search.write_text(
        """
alphahebe:
  prompt_search:
    endpoint: {base_url: http://task/v1, model: task}
    reflection_endpoint:
      base_url: http://reflection/v1
      model: terra
      temperature: 0.7
      request_timeout_s: 42
      max_retries: 0
      max_concurrency: 4
    budget: {max_tokens: 32768}
""".lstrip(),
        encoding="utf-8",
    )
    config = AlphaHebeConfig(
        source=prompt_search,
        search=EvidenceBinding(_run_config(tmp_path), "public-v1"),
        promotion=EvidenceBinding(_run_config(tmp_path), "protected-v1"),
        mutable_role="solver",
        output_directory=tmp_path / "configured-output",
        version=2,
    )
    calls: dict[str, object] = {}

    class FakeBackend:
        def __init__(self, **kwargs):  # noqa: ANN003
            calls["backend"] = kwargs

    class FakeReflection:
        def __init__(self, backend, **kwargs):  # noqa: ANN001, ANN003
            calls["reflection"] = (backend, kwargs)

    result = SimpleNamespace(
        selected="candidate",
        reason="higher_promotion_score",
        to_record=lambda: {"selected": "candidate"},
    )
    monkeypatch.setenv("ALPHAAPOLLO_API_KEY", "secret")
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "http://override/v1")
    monkeypatch.setattr(main_module, "load_config", lambda _path: config)
    monkeypatch.setattr(main_module, "OpenAICompatibleGenerationBackend", FakeBackend)
    monkeypatch.setattr(main_module, "GenerationMessageLLM", FakeReflection)
    monkeypatch.setattr(
        main_module,
        "main",
        lambda value, *, reflection_llm: result,
    )
    output = tmp_path / "run"

    assert main_module._cli(["config.yaml", "--output-directory", str(output)]) == 0

    assert calls["backend"] == {
        "base_url": "http://override/v1",
        "api_key": "secret",
        "max_retries": 0,
        "timeout": 42.0,
        "max_concurrency": 4,
    }
    _backend, reflection_options = calls["reflection"]
    assert reflection_options == {
        "model": "terra",
        "temperature": 0.7,
        "max_tokens": 32768,
        "request_timeout_s": 42.0,
    }
    assert (output / "optimization-result.json").read_text(encoding="utf-8") == (
        '{\n  "selected": "candidate"\n}\n'
    )
    assert "optimization-result.json" in capsys.readouterr().out


def test_cli_uses_codex_subscription_without_api_key(monkeypatch, tmp_path: Path) -> None:
    prompt_search = tmp_path / "prompt-search.yaml"
    prompt_search.write_text(
        """
alphahebe:
  prompt_search:
    reflection_endpoint:
      backend:
        type: codex_subscription
        options:
          timeout_s: 1200
          max_retries: 0
          max_concurrency: 6
          reasoning_effort: medium
      model: gpt-5.6-terra
      temperature: 0.7
    budget: {max_tokens: 32768}
""".lstrip(),
        encoding="utf-8",
    )
    config = AlphaHebeConfig(
        source=prompt_search,
        search=EvidenceBinding(_run_config(tmp_path), "public-v1"),
        promotion=EvidenceBinding(_run_config(tmp_path), "protected-v1"),
        mutable_role="solver",
        output_directory=tmp_path / "output",
    )
    calls: dict[str, object] = {}

    class FakeBackend:
        def __init__(self, **kwargs):  # noqa: ANN003
            calls["backend"] = kwargs

    monkeypatch.delenv("ALPHAAPOLLO_API_KEY", raising=False)
    monkeypatch.setattr(main_module, "load_config", lambda _path: config)
    monkeypatch.setattr(main_module, "CodexSubscriptionGenerationBackend", FakeBackend)
    monkeypatch.setattr(
        main_module,
        "GenerationMessageLLM",
        lambda backend, **kwargs: SimpleNamespace(backend=backend, options=kwargs),
    )
    monkeypatch.setattr(
        main_module,
        "main",
        lambda value, *, reflection_llm: SimpleNamespace(
            selected="seed",
            reason="complete",
            to_record=lambda: {},
        ),
    )

    assert main_module._cli([str(prompt_search)]) == 0
    assert calls["backend"] == {
        "timeout_s": 1200.0,
        "max_retries": 0,
        "max_concurrency": 6,
        "reasoning_effort": "medium",
    }
