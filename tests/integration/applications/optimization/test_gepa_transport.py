"""Apollo generation capabilities are honored by the GEPA integration boundary.

The controlled SDK double keeps this rejection check independent of live model services.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.agents.model import (
    POLICY_SOURCE_REMOTE_ENGINE,
    BackendCapabilities,
)

RUN_IDENTITY = {"test_endpoint": "fake-gepa"}


class RecordingLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[list[dict[str, str]]] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return self.response


def _install_fake_gepa(monkeypatch, *, evaluate_twice: bool = True) -> dict:
    captured: dict = {}

    class Config:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    def optimize_anything(**kwargs):
        captured.update(kwargs)
        assert all("gold" not in example for example in kwargs["dataset"])
        assert all("gold" not in example for example in kwargs["valset"])

        score, side_info = kwargs["evaluator"](
            kwargs["seed_candidate"],
            kwargs["dataset"][0],
        )
        captured["seed_eval"] = (score, side_info)
        candidate = kwargs["config"].reflection.reflection_lm(
            [{"role": "user", "content": "official GEPA reflection prompt"}]
        )
        scores = [score]
        candidates = [kwargs["seed_candidate"]]
        if evaluate_twice:
            improved_score, improved_side_info = kwargs["evaluator"](
                candidate,
                kwargs["valset"][0],
            )
            captured["improved_eval"] = (improved_score, improved_side_info)
            scores.append(improved_score)
            candidates.append(candidate)
        return SimpleNamespace(
            best_candidate=candidates[-1],
            best_idx=len(candidates) - 1,
            candidates=candidates,
            val_aggregate_scores=scores,
            total_metric_calls=len(scores),
        )

    package = types.ModuleType("gepa")
    module = types.ModuleType("gepa.optimize_anything")
    module.optimize_anything = optimize_anything
    module.EngineConfig = Config
    module.GEPAConfig = Config
    module.ReflectionConfig = Config
    package.optimize_anything = module
    monkeypatch.setitem(sys.modules, "gepa", package)
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)
    monkeypatch.setattr(
        "alphahebe.optimization.methods.text.gepa.engine.distribution_version",
        lambda name: "0.1.4" if name == "gepa" else "unknown",
    )
    return captured


def test_adaptive_combee_rejects_sequential_backend_before_creating_run(
    monkeypatch,
    tmp_path,
) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    reflection = RecordingLLM("candidate")
    reflection.run_identity = {"model": "sequential-reflection"}
    reflection.capabilities = BackendCapabilities(
        token_native=False,
        logprobs=False,
        tool_calls=False,
        policy_source=POLICY_SOURCE_REMOTE_ENGINE,
    )
    run_dir = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="concurrent reflection transport"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": f"question-{index}", "gold": "answer"} for index in range(4)],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=reflection,
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=4,
            optimizer_config={
                "run_dir": run_dir,
                "reflection_strategy": "combee",
                "combee": {"batch_controller": {"mode": "adaptive"}},
            },
            run_identity=RUN_IDENTITY,
        )

    assert not run_dir.exists()
