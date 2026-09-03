from __future__ import annotations

import pytest

import alphaapollo.applications.optimization.adapters.prompt as adapter_module
from alphaapollo.applications.optimization.adapters.prompt import ConfiguredPromptSearchMethod
from alphahebe.control import ExecutionCost, RolePromptTarget, text_digest


class _Unused:
    execution_cost = ExecutionCost(prompt_tokens=12, model_calls=2)


def _optimizer(monkeypatch: pytest.MonkeyPatch, result: dict[str, object]):
    captured: dict[str, object] = {}

    def fake_run_prompt_search(config_path: str, **kwargs: object) -> dict[str, object]:
        captured["config_path"] = config_path
        captured.update(kwargs)
        return result

    monkeypatch.setattr(adapter_module, "run_prompt_search", fake_run_prompt_search)
    monkeypatch.setattr(
        adapter_module,
        "_configured_seed_text",
        lambda _path: result.get("seed_text", "seed"),
    )
    optimizer = ConfiguredPromptSearchMethod(
        "prompt-search.yaml",
        target=RolePromptTarget("solver"),
        task_llm=_Unused(),  # type: ignore[arg-type]
        reflection_llm=_Unused(),  # type: ignore[arg-type]
        score_fn=lambda _inst, _completion: (1.0, "ok"),
        run_identity={"experiment": "prompt-optimization"},
    )
    return optimizer, captured


def test_delegates_to_existing_prompt_search_and_keeps_search_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer, captured = _optimizer(
        monkeypatch,
        {
            "optimizer": "gepa",
            "seed_text": "seed",
            "best_text": "better",
            "best_val": 0.8,
            "calls": {"task": 4},
        },
    )

    proposal = optimizer.propose("seed")

    assert proposal.patch.after_text == "better"
    assert proposal.patch.method_id == "gepa"
    assert proposal.patch.target == RolePromptTarget("solver")
    assert proposal.patch.before_digest == text_digest("seed")
    assert proposal.search_record["best_val"] == 0.8
    assert proposal.search_record["workflow_execution_cost"] == {
        "prompt_tokens": 12,
        "completion_tokens": 0,
        "model_calls": 2,
        "tool_calls": 0,
        "wall_seconds": 0.0,
    }
    assert "best_text" not in proposal.search_record
    assert captured["config_path"] == "prompt-search.yaml"
    assert captured["run_identity"] == {"experiment": "prompt-optimization"}


def test_refuses_a_prompt_search_config_with_a_different_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer, captured = _optimizer(
        monkeypatch,
        {"optimizer": "gepa", "seed_text": "stale", "best_text": "better"},
    )

    with pytest.raises(ValueError, match="does not match"):
        optimizer.propose("current")

    assert captured == {}
