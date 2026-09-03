from __future__ import annotations

import sys
from math import inf
from types import ModuleType, SimpleNamespace

import pytest

from alphahebe.methods.frontends.optimize_anything import (
    OptimizeAnythingRequest,
    optimize_anything,
)


def test_frontend_records_engine_and_delegates_evaluation(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeConfig:
        def __init__(self, **kwargs):  # noqa: ANN003
            calls["config"] = kwargs

    def fake_optimize(seed, **kwargs):  # noqa: ANN001, ANN003
        calls["seed"] = seed
        calls["score"] = kwargs["evaluator"]("child")
        return SimpleNamespace(best_candidate="child", best_score=0.75, metadata={"run": 1})

    package = ModuleType("gepa")
    module = ModuleType("gepa.optimize_anything")
    module.OptimizeAnythingConfig = FakeConfig
    module.optimize_anything = fake_optimize
    monkeypatch.setitem(sys.modules, "gepa", package)
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)

    evaluated: list[str] = []

    def evaluate(candidate: str):
        evaluated.append(candidate)
        return 0.75, {"feedback": "measured"}

    result = optimize_anything(
        OptimizeAnythingRequest(
            seed_candidate="seed",
            objective="improve",
            engine="gepa",
            max_evals=3,
            engine_config={"reflection": "configured"},
        ),
        evaluate_trial=evaluate,
    )

    assert evaluated == ["child"]
    assert calls["config"] == {
        "engine": "gepa",
        "max_evals": 3,
        "engine_config": {"reflection": "configured"},
        "run_dir": None,
    }
    assert result.candidate == "child"
    assert result.frontend == "optimize_anything"
    assert result.engine == "gepa"
    assert result.metadata == {"run": 1}


def test_frontend_rejects_unavailable_legacy_gepa(monkeypatch) -> None:
    package = ModuleType("gepa")
    module = ModuleType("gepa.optimize_anything")
    monkeypatch.setitem(sys.modules, "gepa", package)
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)

    with pytest.raises(ImportError, match="public multi-engine"):
        optimize_anything(
            OptimizeAnythingRequest("seed", "improve", "gepa", 1),
            evaluate_trial=lambda _candidate: (0.0, {}),
        )


def test_frontend_accepts_multi_component_candidates(monkeypatch) -> None:
    class FakeConfig:
        def __init__(self, **_kwargs):  # noqa: ANN003
            pass

    module = ModuleType("gepa.optimize_anything")
    module.OptimizeAnythingConfig = FakeConfig
    module.optimize_anything = lambda seed, **_kwargs: SimpleNamespace(
        best_candidate={**seed, "tool": "improved"},
        best_score=1.0,
        metadata={},
    )
    monkeypatch.setitem(sys.modules, "gepa", ModuleType("gepa"))
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)

    result = optimize_anything(
        OptimizeAnythingRequest(
            seed_candidate={"prompt": "solve", "tool": "search"},
            objective="improve",
            engine="gepa",
            max_evals=2,
        ),
        evaluate_trial=lambda _candidate: (1.0, {}),
    )

    assert result.candidate == {"prompt": "solve", "tool": "improved"}


def test_frontend_rejects_non_finite_score(monkeypatch) -> None:
    class FakeConfig:
        def __init__(self, **_kwargs):  # noqa: ANN003
            pass

    module = ModuleType("gepa.optimize_anything")
    module.OptimizeAnythingConfig = FakeConfig
    module.optimize_anything = lambda *_args, **_kwargs: SimpleNamespace(
        best_candidate="candidate",
        best_score=inf,
        metadata={},
    )
    monkeypatch.setitem(sys.modules, "gepa", ModuleType("gepa"))
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)

    with pytest.raises(ValueError, match="non-finite"):
        optimize_anything(
            OptimizeAnythingRequest("seed", "improve", "gepa", 1),
            evaluate_trial=lambda _candidate: (0.0, {}),
        )


@pytest.mark.parametrize(
    ("run_dir", "error"),
    [("", ValueError), ("   ", ValueError), (3, TypeError)],
)
def test_request_rejects_invalid_run_directory_before_upstream_import(
    run_dir: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error, match="run_dir"):
        OptimizeAnythingRequest("seed", "improve", "gepa", 1, run_dir=run_dir)  # type: ignore[arg-type]


def test_frontend_rejects_non_mapping_engine_metadata(monkeypatch) -> None:
    class FakeConfig:
        def __init__(self, **_kwargs):  # noqa: ANN003
            pass

    module = ModuleType("gepa.optimize_anything")
    module.OptimizeAnythingConfig = FakeConfig
    module.optimize_anything = lambda *_args, **_kwargs: SimpleNamespace(
        best_candidate="candidate",
        best_score=1.0,
        metadata=["not", "a", "mapping"],
    )
    monkeypatch.setitem(sys.modules, "gepa", ModuleType("gepa"))
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", module)

    with pytest.raises(TypeError, match="non-mapping metadata"):
        optimize_anything(
            OptimizeAnythingRequest("seed", "improve", "gepa", 1),
            evaluate_trial=lambda _candidate: (0.0, {}),
        )
