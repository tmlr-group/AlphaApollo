"""Contract tests for the official GEPA prompt-search adapter."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.prompt import UnscorableTaskSample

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


def _install_fake_combee(monkeypatch) -> None:
    strategy_module = types.ModuleType("alphahebe.optimization.methods.text.gepa.reflection.combee")

    class Strategy:
        def __init__(self, lm, **kwargs):  # noqa: ANN001
            self.lm = lm
            self.kwargs = kwargs

    strategy_module.AlphaHebeComBEEReflectionLM = Strategy
    strategy_module.build_reflection_template = lambda **kwargs: str(kwargs)
    strategy_module.contextualize_reflection_template = lambda template, **kwargs: (
        f"{kwargs}:{template}"
    )
    strategy_module.validate_reflection_templates = lambda *args: None
    monkeypatch.setitem(
        sys.modules,
        "alphahebe.optimization.methods.text.gepa.reflection.combee",
        strategy_module,
    )


def test_calls_official_optimize_anything_with_gold_free_examples(monkeypatch) -> None:
    captured = _install_fake_gepa(monkeypatch)
    task = RecordingLLM("task completion")
    reflection = RecordingLLM("improved system prompt")
    gold = "GROUND-TRUTH-SENTINEL"

    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    best, extras = optimize_text(
        seed_text="seed system prompt",
        trainset=[{"problem": "train question", "gold": gold}],
        valset=[{"problem": "validation question", "gold": gold}],
        task_llm=task,
        reflection_llm=reflection,
        score_fn=lambda inst, completion: (
            float(str(inst["problem"]).startswith("validation")),
            "WRONG: gold-free diagnostic.",
        ),
        budget=ComputeBudget(
            task_calls=10,
            reflection_calls=10,
            verify_calls=10,
            wall_time_s=1e9,
        ),
        steps=1,
        batch_size=1,
        optimizer_config={
            "objective": "Improve the system prompt.",
            "background": "AIME-style QA.",
        },
    )

    assert best == "improved system prompt"
    assert captured["objective"] == "Improve the system prompt."
    assert captured["background"] == "AIME-style QA."
    assert captured["config"].engine.max_candidate_proposals == 1
    assert captured["config"].engine.parallel is False
    assert captured["config"].reflection.reflection_minibatch_size == 1
    assert captured["seed_eval"][1]["Input"] == "train question"
    assert captured["seed_eval"][1]["Output"] == "task completion"
    assert gold not in repr(captured["dataset"])
    assert gold not in repr(captured["valset"])
    assert gold not in repr(captured["seed_eval"])
    assert extras["backend"] == "gepa"
    assert extras["backend_version"] == "0.1.4"
    assert extras["reflection_strategy"] == "standard"
    assert extras["calls"] == {"task": 2, "reflection": 1, "verify": 2}
    assert extras["best_val"] == 1.0


def test_parallel_evaluation_requires_explicit_thread_safety(monkeypatch) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="task_llm, score_fn"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"evaluation": {"parallel": True, "max_workers": 2}},
        )


def test_parallel_evaluation_is_forwarded_for_thread_safe_components(
    monkeypatch,
) -> None:
    captured = _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    task = RecordingLLM("completion")
    task.thread_safe = True

    def score_fn(inst, completion):  # noqa: ANN001, ARG001
        return 0.0, "feedback"

    score_fn.thread_safe = True
    optimize_text(
        seed_text="seed",
        trainset=[{"problem": "question", "gold": "answer"}],
        valset=[{"problem": "validation", "gold": "answer"}],
        task_llm=task,
        reflection_llm=RecordingLLM("candidate"),
        score_fn=score_fn,
        steps=1,
        batch_size=1,
        optimizer_config={"evaluation": {"parallel": True, "max_workers": 3}},
    )

    assert captured["config"].engine.parallel is True
    assert captured["config"].engine.max_workers == 3


def test_budget_exhaustion_returns_last_known_candidate(monkeypatch) -> None:
    captured = _install_fake_gepa(monkeypatch)

    def exceed_budget(**kwargs):
        captured.update(kwargs)
        kwargs["evaluator"](kwargs["seed_candidate"], kwargs["dataset"][0])
        kwargs["evaluator"]("unreachable", kwargs["dataset"][0])

    sys.modules["gepa.optimize_anything"].optimize_anything = exceed_budget

    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    best, extras = optimize_text(
        seed_text="seed",
        trainset=[{"problem": "question", "gold": "answer"}],
        valset=[],
        task_llm=RecordingLLM("completion"),
        reflection_llm=RecordingLLM("candidate"),
        score_fn=lambda inst, completion: (0.0, "gold-free feedback"),
        budget=ComputeBudget(
            task_calls=1,
            reflection_calls=1,
            verify_calls=2,
            wall_time_s=1e9,
        ),
        steps=2,
        batch_size=1,
    )

    assert best == "seed"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"] == {"task": 1, "reflection": 0, "verify": 1}


def test_existing_run_state_requires_explicit_resume(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch)
    (tmp_path / "gepa_state.bin").write_bytes(b"existing")

    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="resume=true"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"run_dir": str(tmp_path)},
            run_identity=RUN_IDENTITY,
        )


def test_resume_rejects_legacy_state_without_manifest(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch)
    (tmp_path / "gepa_state.bin").write_bytes(b"legacy")
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="no AlphaHebe run manifest"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[{"problem": "validation", "gold": "answer"}],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"run_dir": str(tmp_path), "resume": True},
            run_identity=RUN_IDENTITY,
        )


def test_resume_rejects_state_from_different_run_identity(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    common = {
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [{"problem": "validation", "gold": "answer"}],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM("candidate"),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
    }
    optimize_text(
        seed_text="old seed",
        optimizer_config={"run_dir": str(tmp_path)},
        run_identity=RUN_IDENTITY,
        **common,
    )
    (tmp_path / "gepa_state.bin").write_bytes(b"state")

    with pytest.raises(ValueError, match="run identity"):
        optimize_text(
            seed_text="new seed",
            optimizer_config={"run_dir": str(tmp_path), "resume": True},
            run_identity=RUN_IDENTITY,
            **common,
        )


@pytest.mark.parametrize(
    ("resume_config", "resume_seed"),
    [
        (
            {
                "reflection_strategy": "combee",
                "combee": {"duplication_factor": 3, "batch_reflection": True},
            },
            0,
        ),
        (
            {
                "reflection_strategy": "combee",
                "combee": {"duplication_factor": 2, "batch_reflection": False},
            },
            0,
        ),
        ({"reflection_strategy": "standard"}, 0),
        (
            {
                "reflection_strategy": "combee",
                "combee": {"duplication_factor": 2, "batch_reflection": True},
            },
            1,
        ),
    ],
)
def test_resume_rejects_changed_combee_identity(
    monkeypatch,
    tmp_path,
    resume_config,
    resume_seed,
) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    _install_fake_combee(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    common = {
        "seed_text": "seed",
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [{"problem": "validation", "gold": "answer"}],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM("candidate"),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    initial_strategy = {
        "reflection_strategy": "combee",
        "combee": {"duplication_factor": 2, "batch_reflection": True},
    }
    optimize_text(
        budget=ComputeBudget(wall_time_s=1e9, seed=0),
        optimizer_config={"run_dir": str(tmp_path), **initial_strategy},
        **common,
    )
    (tmp_path / "gepa_state.bin").write_bytes(b"state")

    with pytest.raises(ValueError, match="run identity"):
        optimize_text(
            budget=ComputeBudget(wall_time_s=1e9, seed=resume_seed),
            optimizer_config={
                "run_dir": str(tmp_path),
                "resume": True,
                **resume_config,
            },
            **common,
        )


def test_resume_rejects_changed_installed_gepa_version(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    common = {
        "seed_text": "seed",
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [{"problem": "validation", "gold": "answer"}],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM("candidate"),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    optimize_text(optimizer_config={"run_dir": str(tmp_path)}, **common)
    (tmp_path / "gepa_state.bin").write_bytes(b"state")
    monkeypatch.setattr(
        "alphahebe.optimization.methods.text.gepa.engine.distribution_version",
        lambda name: "0.1.5" if name == "gepa" else "unknown",
    )

    with pytest.raises(ValueError, match="run identity"):
        optimize_text(
            optimizer_config={"run_dir": str(tmp_path), "resume": True},
            **common,
        )


def test_resume_rejects_changed_reflection_model_identity(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    class IdentifiedLLM(RecordingLLM):
        def __init__(self, model: str) -> None:
            super().__init__("candidate")
            self.run_identity = {"model": model, "temperature": 0.0}

    common = {
        "seed_text": "seed",
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [{"problem": "validation", "gold": "answer"}],
        "task_llm": RecordingLLM("completion"),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    optimize_text(
        reflection_llm=IdentifiedLLM("terra-a"),
        optimizer_config={"run_dir": str(tmp_path)},
        **common,
    )
    (tmp_path / "gepa_state.bin").write_bytes(b"state")

    with pytest.raises(ValueError, match="run identity"):
        optimize_text(
            reflection_llm=IdentifiedLLM("terra-b"),
            optimizer_config={"run_dir": str(tmp_path), "resume": True},
            **common,
        )


def test_gepa_resume_requires_run_dir(monkeypatch) -> None:
    _install_fake_gepa(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="requires run_dir"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"resume": True},
        )


def test_gepa_persisted_run_requires_identity(monkeypatch, tmp_path) -> None:
    _install_fake_gepa(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="run_identity"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"run_dir": str(tmp_path)},
        )


@pytest.mark.parametrize(
    "optimizer_config",
    [
        {"run_dir": False},
        {"resume": "false"},
        {"objective": 1},
        {"background": []},
        {"candidate_selection_strategy": ""},
    ],
)
def test_gepa_rejects_coerced_option_values(monkeypatch, optimizer_config) -> None:
    _install_fake_gepa(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(TypeError):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config=optimizer_config,
            run_identity=RUN_IDENTITY,
        )


def test_gepa_rejects_nonfinite_score(monkeypatch) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match="finite"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[{"problem": "validation", "gold": "answer"}],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (float("nan"), "feedback"),
            steps=1,
            batch_size=1,
        )


def test_combee_strategy_is_explicit_and_uses_effective_config(monkeypatch) -> None:
    captured = _install_fake_gepa(monkeypatch, evaluate_twice=False)
    _install_fake_combee(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    _, extras = optimize_text(
        seed_text="seed",
        trainset=[{"problem": "question", "gold": "hidden"}],
        valset=[{"problem": "validation", "gold": "hidden"}],
        task_llm=RecordingLLM("completion"),
        reflection_llm=RecordingLLM("candidate"),
        score_fn=lambda inst, completion: (0.0, "feedback"),
        budget=ComputeBudget(
            task_calls=1,
            reflection_calls=8,
            verify_calls=1,
            wall_time_s=1e9,
            seed=17,
        ),
        steps=1,
        batch_size=1,
        optimizer_config={
            "reflection_strategy": "combee",
            "combee": {"duplication_factor": 3, "batch_reflection": False},
        },
    )

    strategy = captured["config"].reflection.reflection_strategy
    assert strategy.__class__.__name__ == "Strategy"
    assert strategy.kwargs["duplication_factor"] == 3
    assert strategy.kwargs["batch_reflection"] is False
    assert strategy.kwargs["seed"] == 17
    assert extras["reflection_strategy"] == "combee"
    assert extras["combee"] == {
        "duplication_factor": 3,
        "batch_reflection": False,
        "map_prompt_template": None,
        "aggregation_prompt_template": None,
        "require_concurrent_transport": False,
        "retry": {
            "cache_completed_calls": True,
            "restore_rng_on_failure": True,
        },
        "batch_controller": None,
        "last_reflection_diagnostics": [],
    }


@pytest.mark.parametrize(
    "optimizer_config",
    [
        {"reflection_strategy": "unknown"},
        {"reflection_strategy": 1},
        {"reflection_strategy": "standard", "combee": {}},
        {"reflection_strategy": "combee", "combee": []},
        {"reflection_strategy": "combee", "combee": {"duplication_factor": True}},
        {"reflection_strategy": "combee", "combee": {"batch_reflection": 1}},
        {"reflection_strategy": "combee", "combee": {"map_prompt_template": 1}},
        {"reflection_strategy": "combee", "combee": {"map_prompt_template": {}}},
        {
            "reflection_strategy": "combee",
            "combee": {"map_prompt_template": {"": "<curr_param><side_info>"}},
        },
        {
            "reflection_strategy": "combee",
            "combee": {"map_prompt_template": {"solver": "<curr_param><side_info>"}},
        },
        {"reflection_strategy": "combee", "combee": {"unknown": 1}},
    ],
)
def test_gepa_rejects_invalid_combee_configuration(monkeypatch, optimizer_config) -> None:
    _install_fake_gepa(monkeypatch)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises((TypeError, ValueError)):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config=optimizer_config,
        )


@pytest.mark.parametrize(
    ("combee", "message"),
    [
        (
            {"batch_reflection": False, "batch_controller": {"mode": "adaptive"}},
            "batch_reflection=true",
        ),
        (
            {"batch_controller": {"mode": "adaptive"}},
            "requires run_dir",
        ),
    ],
)
def test_adaptive_combee_rejects_unusable_configuration(
    monkeypatch,
    combee,
    message,
) -> None:
    _install_fake_gepa(monkeypatch, evaluate_twice=False)
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    with pytest.raises(ValueError, match=message):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": f"question-{index}", "gold": "answer"} for index in range(4)],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=4,
            optimizer_config={
                "reflection_strategy": "combee",
                "combee": combee,
            },
        )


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


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": -1}, "steps"),
        ({"batch_size": 0}, "batch_size"),
        ({"steps": 1, "trainset": []}, "trainset"),
    ],
)
def test_rejects_invalid_run_shape(monkeypatch, kwargs, message) -> None:
    _install_fake_gepa(monkeypatch)

    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    call = {
        "seed_text": "seed",
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM("candidate"),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
    }
    call.update(kwargs)
    with pytest.raises(ValueError, match=message):
        optimize_text(**call)


def test_unclean_runtime_sample_is_persisted_but_never_scored(
    monkeypatch,
) -> None:
    captured = _install_fake_gepa(monkeypatch, evaluate_twice=False)
    scored = False

    class UncleanSampler:
        def sample(self, system_prompt, problem):  # noqa: ARG002
            raise UnscorableTaskSample("max_turns", "/durable/sample/traj.jsonl")

    def score_fn(inst, completion):  # noqa: ARG001
        nonlocal scored
        scored = True
        return 1.0, "should not run"

    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    _, extras = optimize_text(
        seed_text="seed",
        trainset=[{"problem": "question", "gold": "hidden"}],
        valset=[{"problem": "validation", "gold": "hidden"}],
        task_llm=UncleanSampler(),
        reflection_llm=RecordingLLM("candidate"),
        score_fn=score_fn,
        budget=ComputeBudget(
            task_calls=1,
            reflection_calls=1,
            verify_calls=1,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=1,
    )

    assert scored is False
    assert captured["seed_eval"][0] == 0.0
    assert captured["seed_eval"][1]["Feedback"].startswith("SAMPLE-INVALID")
    assert extras["calls"]["verify"] == 0
    assert len(extras["trajectory_locations"]) == 1
    assert extras["trajectory_locations"] == ["/durable/sample/traj.jsonl"]
