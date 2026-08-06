"""Contract tests for the official SkillOpt ReflACT adapter."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from alphaapollo.learning.text_opt.budget import Budget, BudgetExceeded, Meter

RUN_IDENTITY = {"test_endpoint": "fake-skillopt"}


class RecordingLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[list[dict[str, str]]] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return self.response


def _install_fake_skillopt(monkeypatch) -> dict:
    captured: dict = {}

    @dataclass
    class BatchSpec:
        phase: str
        split: str
        seed: int
        batch_size: int
        payload: object | None = None
        metadata: dict | None = None

    class BaseDataLoader:
        def setup(self, cfg: dict) -> None:
            self.cfg = cfg

    reflect_module = types.ModuleType("skillopt.gradient.reflect")
    aggregate_module = types.ModuleType("skillopt.gradient.aggregate")

    def unpatched_chat_optimizer(**kwargs):
        raise AssertionError(f"AlphaApollo did not bridge SkillOpt chat_optimizer: {kwargs}")

    def missing_prompt(name: str) -> str:
        raise FileNotFoundError(name)

    reflect_module.chat_optimizer = unpatched_chat_optimizer
    aggregate_module.chat_optimizer = unpatched_chat_optimizer
    reflect_module.load_prompt = missing_prompt
    aggregate_module.load_prompt = missing_prompt

    class EnvAdapter:
        def setup(self, cfg: dict) -> None:
            self._cfg = dict(cfg)

        def reflect(
            self,
            results: list[dict],
            skill_content: str,
            out_dir: str,
            **kwargs,
        ) -> list[dict]:
            del out_dir, kwargs
            system = reflect_module.load_prompt("analyst_error_full_rewrite")
            response, _ = reflect_module.chat_optimizer(
                system=system,
                user=f"Current skill:\n{skill_content}\n\nTrajectories:\n{results}",
                stage="analyst",
            )
            patch = json.loads(response)
            patch["source_type"] = "failure"
            patch["batch_size"] = len(results)
            return [patch]

    class ReflACTTrainer:
        def __init__(self, cfg: dict, adapter: EnvAdapter) -> None:
            captured["trainer_init"] = True
            captured["cfg"] = cfg
            captured["adapter"] = adapter
            self.cfg = cfg
            self.adapter = adapter

        def train(self) -> dict:
            captured["train_called"] = True
            assert self.cfg["skill_update_mode"] == "full_rewrite_minibatch"
            assert self.cfg["failure_only"] is False
            assert self.adapter.failure_only is False
            self.adapter.setup(self.cfg)
            loader = self.adapter.get_dataloader()
            loader.setup(self.cfg)
            seed_text = Path(self.cfg["skill_init"]).read_text(encoding="utf-8")

            batch = loader.build_train_batch(
                batch_size=self.cfg["batch_size"],
                seed=self.cfg["seed"] + 1,
            )
            env = self.adapter.build_env_from_batch(batch)
            step_dir = Path(self.cfg["out_root"]) / "steps" / "step_0001"
            results = self.adapter.rollout(env, seed_text, str(step_dir / "rollout"))
            captured["rollout_results"] = results
            conversation_path = (
                step_dir / "rollout" / "predictions" / str(results[0]["id"]) / "conversation.json"
            )
            captured["conversation"] = json.loads(conversation_path.read_text(encoding="utf-8"))

            patches = self.adapter.reflect(
                results,
                seed_text,
                str(step_dir),
                prediction_dir=str(step_dir / "rollout" / "predictions"),
            )
            captured["patches"] = patches
            best = patches[0]["patch"]["skill_candidates"][0]["new_skill"]
            Path(self.cfg["out_root"]).mkdir(parents=True, exist_ok=True)
            (Path(self.cfg["out_root"]) / "best_skill.md").write_text(best, encoding="utf-8")
            return {
                "best_selection_hard": 1.0,
                "baseline_selection_hard": 0.0,
                "total_steps": 1,
                "total_accepts": 1,
                "total_rejects": 0,
                "total_skips": 0,
            }

    modules = {
        "skillopt": types.ModuleType("skillopt"),
        "skillopt.datasets": types.ModuleType("skillopt.datasets"),
        "skillopt.datasets.base": types.ModuleType("skillopt.datasets.base"),
        "skillopt.engine": types.ModuleType("skillopt.engine"),
        "skillopt.engine.trainer": types.ModuleType("skillopt.engine.trainer"),
        "skillopt.envs": types.ModuleType("skillopt.envs"),
        "skillopt.envs.base": types.ModuleType("skillopt.envs.base"),
        "skillopt.gradient": types.ModuleType("skillopt.gradient"),
        "skillopt.gradient.reflect": reflect_module,
        "skillopt.gradient.aggregate": aggregate_module,
    }
    modules["skillopt.datasets.base"].BaseDataLoader = BaseDataLoader
    modules["skillopt.datasets.base"].BatchSpec = BatchSpec
    modules["skillopt.engine.trainer"].ReflACTTrainer = ReflACTTrainer
    modules["skillopt.envs.base"].EnvAdapter = EnvAdapter
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return captured


def test_calls_official_reflact_trainer_with_metered_gold_free_adapter(
    monkeypatch,
    tmp_path,
) -> None:
    captured = _install_fake_skillopt(monkeypatch)
    task = RecordingLLM("unboxed answer")
    reflection = RecordingLLM(
        json.dumps(
            {
                "patch": {
                    "reasoning": "Add the missing response format.",
                    "skill_candidates": [
                        {
                            "title": "Require boxed answers",
                            "change_summary": ["Require a final boxed integer."],
                            "new_skill": "improved system prompt",
                        }
                    ],
                }
            }
        )
    )
    gold = "GROUND-TRUTH-SENTINEL"

    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    best, extras = optimize_text(
        seed_text="seed system prompt",
        trainset=[{"problem": "train question", "gold": gold}],
        valset=[{"problem": "validation question", "gold": gold}],
        task_llm=task,
        reflection_llm=reflection,
        score_fn=lambda inst, completion: (0.0, "FORMAT-INVALID: add a box."),
        budget=Budget(
            task_calls=10,
            reflection_calls=10,
            verify_calls=10,
            wall_time_s=1e9,
        ),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-run")},
        run_identity=RUN_IDENTITY,
    )

    assert captured["trainer_init"] is True
    assert captured["train_called"] is True
    assert best == "improved system prompt"
    assert captured["cfg"]["num_epochs"] == 1
    assert captured["cfg"]["analyst_workers"] == 1
    assert captured["rollout_results"][0]["fail_reason"] == "FORMAT-INVALID: add a box."
    assert gold not in repr(captured["rollout_results"])
    assert gold not in repr(captured["conversation"])
    assert gold not in repr(reflection.messages)
    assert "complete replacement skill document" in reflection.messages[0][0]["content"]
    assert extras["backend"] == "skillopt"
    assert extras["best_val"] == 1.0
    assert extras["calls"] == {"task": 1, "reflection": 1, "verify": 1}
    assert extras["run_dir"] == str(tmp_path / "skillopt-run")


def test_restores_skillopt_model_bridge_after_training(monkeypatch, tmp_path) -> None:
    _install_fake_skillopt(monkeypatch)
    original_reflect = sys.modules["skillopt.gradient.reflect"].chat_optimizer
    original_aggregate = sys.modules["skillopt.gradient.aggregate"].chat_optimizer
    original_reflect_prompt = sys.modules["skillopt.gradient.reflect"].load_prompt
    original_aggregate_prompt = sys.modules["skillopt.gradient.aggregate"].load_prompt

    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    optimize_text(
        seed_text="seed",
        trainset=[{"problem": "question", "gold": "answer"}],
        valset=[],
        task_llm=RecordingLLM("completion"),
        reflection_llm=RecordingLLM('{"patch":{"skill_candidates":[{"new_skill":"candidate"}]}}'),
        score_fn=lambda inst, completion: (0.0, "feedback"),
        budget=Budget(wall_time_s=1e9),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "restore-run")},
        run_identity=RUN_IDENTITY,
    )

    assert sys.modules["skillopt.gradient.reflect"].chat_optimizer is original_reflect
    assert sys.modules["skillopt.gradient.aggregate"].chat_optimizer is original_aggregate
    assert sys.modules["skillopt.gradient.reflect"].load_prompt is original_reflect_prompt
    assert sys.modules["skillopt.gradient.aggregate"].load_prompt is original_aggregate_prompt


def test_rejects_scores_outside_skillopt_normalized_contract(
    monkeypatch,
    tmp_path,
) -> None:
    _install_fake_skillopt(monkeypatch)

    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (2.0, "feedback"),
            budget=Budget(wall_time_s=1e9),
            steps=1,
            batch_size=1,
            optimizer_config={"run_dir": str(tmp_path / "score-run")},
            run_identity=RUN_IDENTITY,
        )


def test_existing_run_state_requires_explicit_resume(monkeypatch, tmp_path) -> None:
    _install_fake_skillopt(monkeypatch)
    run_dir = tmp_path / "existing-run"
    run_dir.mkdir()
    (run_dir / "history.json").write_text("[]", encoding="utf-8")

    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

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
            optimizer_config={"run_dir": str(run_dir)},
            run_identity=RUN_IDENTITY,
        )


def test_skillopt_rejects_non_path_run_dir(monkeypatch) -> None:
    _install_fake_skillopt(monkeypatch)
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    with pytest.raises(TypeError, match="run_dir"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=RecordingLLM("completion"),
            reflection_llm=RecordingLLM("candidate"),
            score_fn=lambda inst, completion: (0.0, "feedback"),
            steps=1,
            batch_size=1,
            optimizer_config={"run_dir": False},
            run_identity=RUN_IDENTITY,
        )


def test_skillopt_persisted_run_requires_identity(monkeypatch, tmp_path) -> None:
    _install_fake_skillopt(monkeypatch)
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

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


def test_resume_rejects_state_from_different_seed(monkeypatch, tmp_path) -> None:
    _install_fake_skillopt(monkeypatch)
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    run_dir = tmp_path / "resume-run"
    common = {
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM(
            '{"patch":{"skill_candidates":[{"new_skill":"candidate"}]}}'
        ),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
    }
    optimize_text(
        seed_text="old seed",
        optimizer_config={"run_dir": str(run_dir)},
        run_identity=RUN_IDENTITY,
        **common,
    )
    (run_dir / "runtime_state.json").write_text('{"last_completed_step":1}', encoding="utf-8")

    with pytest.raises(ValueError, match="run identity"):
        optimize_text(
            seed_text="new seed",
            optimizer_config={"run_dir": str(run_dir), "resume": True},
            run_identity=RUN_IDENTITY,
            **common,
        )


def test_skillopt_resume_requires_run_dir(monkeypatch) -> None:
    _install_fake_skillopt(monkeypatch)
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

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


def test_skillopt_resume_rejects_empty_history_without_runtime_state(monkeypatch, tmp_path) -> None:
    _install_fake_skillopt(monkeypatch)
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    run_dir = tmp_path / "empty-history"
    common = {
        "seed_text": "seed",
        "trainset": [{"problem": "question", "gold": "answer"}],
        "valset": [],
        "task_llm": RecordingLLM("completion"),
        "reflection_llm": RecordingLLM(
            '{"patch":{"skill_candidates":[{"new_skill":"candidate"}]}}'
        ),
        "score_fn": lambda inst, completion: (0.0, "feedback"),
        "steps": 1,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    optimize_text(optimizer_config={"run_dir": str(run_dir)}, **common)
    (run_dir / "history.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="runtime_state.json"):
        optimize_text(
            optimizer_config={"run_dir": str(run_dir), "resume": True},
            **common,
        )


def test_interrupted_summary_recovers_persisted_best_score(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import (
        _recover_interrupted_summary,
    )

    (tmp_path / "runtime_state.json").write_text(
        json.dumps(
            {
                "last_completed_step": 0,
                "current_score": 1.0,
                "best_score": 1.0,
                "best_step": 0,
            }
        ),
        encoding="utf-8",
    )
    summary: dict = {}

    _recover_interrupted_summary(tmp_path, summary)

    assert summary["baseline_selection_hard"] == 1.0
    assert summary["best_selection_hard"] == 1.0
    assert summary["recovered_runtime_state"] is True


def test_scoring_error_completed_after_deadline_raises_budget_error() -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import _score_completion

    clock = {"now": 0.0}
    meter = Meter(Budget(verify_calls=1, wall_time_s=1.0), now=lambda: clock["now"])

    def late_error(inst, completion):  # noqa: ARG001
        clock["now"] = 2.0
        raise RuntimeError("late")

    with pytest.raises(BudgetExceeded, match="wall-time"):
        _score_completion(late_error, meter, {"problem": "p", "gold": "g"}, "c")
