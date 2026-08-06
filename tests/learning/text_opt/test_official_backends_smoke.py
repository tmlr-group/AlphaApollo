"""CPU smoke tests against the installed official GEPA and SkillOpt packages."""

from __future__ import annotations

import json

import pytest

from alphaapollo.learning.text_opt.budget import Budget

pytest.importorskip("gepa")
pytest.importorskip("skillopt")

RUN_IDENTITY = {"test_endpoint": "official-backend-smoke"}


class CandidateAwareTaskLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        return "good completion" if "improved" in system else "bad completion"


class MixedCandidateAwareTaskLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        question = messages[-1]["content"]
        if "improved" in system or question == "already-good":
            return "good completion"
        return "bad completion"


class GEPAReflectionLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return "```\nimproved prompt\n```"


class SkillOptReflectionLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return json.dumps(
            {
                "patch": {
                    "reasoning": "Fix the observed failure.",
                    "skill_candidates": [
                        {
                            "title": "Improved",
                            "change_summary": ["Fix failure"],
                            "new_skill": "improved prompt",
                        }
                    ],
                }
            }
        )


class MixedSkillOptReflectionLLM:
    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        self.system_prompts.append(system)
        if system.startswith("You will be given complete skill candidates"):
            return json.dumps(
                {
                    "reasoning": "Combine failure and success evidence.",
                    "skill_candidates": [
                        {
                            "title": "Improved",
                            "change_summary": ["Retain success and fix failure"],
                            "new_skill": "improved prompt",
                            "support_count": 2,
                            "source_type": "mixed",
                        }
                    ],
                }
            )
        source = "failure" if "failed agent trajectories" in system else "success"
        return json.dumps(
            {
                "batch_size": 1,
                "failure_summary": [],
                "success_patterns": [],
                "patch": {
                    "reasoning": f"Learn from {source}.",
                    "skill_candidates": [
                        {
                            "title": source.title(),
                            "change_summary": [f"Use {source} evidence"],
                            "new_skill": f"{source} candidate",
                        }
                    ],
                },
            }
        )


def _score(inst, completion) -> tuple[float, str]:  # noqa: ARG001
    return float(completion.startswith("good")), "gold-free feedback"


def _budget() -> Budget:
    return Budget(
        task_calls=10,
        reflection_calls=4,
        verify_calls=10,
        wall_time_s=60,
    )


def test_official_gepa_one_step_improves_candidate() -> None:
    from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=GEPAReflectionLLM(),
        score_fn=_score,
        budget=_budget(),
        steps=1,
        batch_size=1,
    )

    assert best == "improved prompt"
    assert extras["best_val"] == 1.0
    assert extras["candidate_count"] == 2


def test_official_gepa_reflection_budget_stops_run() -> None:
    from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=GEPAReflectionLLM(),
        score_fn=_score,
        budget=Budget(
            task_calls=10,
            reflection_calls=0,
            verify_calls=10,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=1,
    )

    assert best == "seed prompt"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["reflection"] == 0


def test_official_gepa_resumes_bound_state(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

    run_dir = tmp_path / "gepa-resume"
    common = {
        "seed_text": "seed prompt",
        "trainset": [{"problem": "train", "gold": "hidden"}],
        "valset": [{"problem": "val", "gold": "hidden"}],
        "task_llm": CandidateAwareTaskLLM(),
        "reflection_llm": GEPAReflectionLLM(),
        "score_fn": _score,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    first, _ = optimize_text(
        budget=_budget(),
        steps=1,
        optimizer_config={"run_dir": str(run_dir)},
        **common,
    )
    resumed, extras = optimize_text(
        budget=Budget(
            task_calls=10,
            reflection_calls=0,
            verify_calls=10,
            wall_time_s=60,
        ),
        steps=2,
        optimizer_config={"run_dir": str(run_dir), "resume": True},
        **common,
    )

    assert first == "improved prompt"
    assert resumed == "improved prompt"
    assert extras["calls"]["reflection"] == 0


def test_official_skillopt_one_step_reaches_accept_new_best(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=SkillOptReflectionLLM(),
        score_fn=_score,
        budget=_budget(),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "improved prompt\n"
    assert extras["best_val"] == 1.0
    assert extras["skillopt_summary"]["total_steps"] == 1
    assert extras["skillopt_summary"]["total_accepts"] == 1


def test_official_skillopt_resumes_from_runtime_state(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    run_dir = tmp_path / "skillopt-resume"
    common = {
        "seed_text": "seed prompt",
        "trainset": [{"problem": "train", "gold": "hidden"}],
        "valset": [{"problem": "val", "gold": "hidden"}],
        "task_llm": CandidateAwareTaskLLM(),
        "reflection_llm": SkillOptReflectionLLM(),
        "score_fn": _score,
        "budget": _budget(),
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    optimize_text(
        steps=1,
        optimizer_config={"run_dir": str(run_dir)},
        **common,
    )
    best, _ = optimize_text(
        steps=2,
        optimizer_config={"run_dir": str(run_dir), "resume": True},
        **common,
    )
    state = json.loads((run_dir / "runtime_state.json").read_text(encoding="utf-8"))

    assert best == "improved prompt\n"
    assert state["last_completed_step"] == 2


def test_official_skillopt_reflects_on_success_and_failure(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    reflection = MixedSkillOptReflectionLLM()
    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[
            {"problem": "needs-improvement", "gold": "hidden"},
            {"problem": "already-good", "gold": "hidden"},
        ],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=MixedCandidateAwareTaskLLM(),
        reflection_llm=reflection,
        score_fn=_score,
        budget=Budget(
            task_calls=10,
            reflection_calls=3,
            verify_calls=10,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=2,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-mixed-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "improved prompt\n"
    assert extras["best_val"] == 1.0
    assert extras["calls"]["reflection"] == 3
    assert any("failed agent trajectories" in prompt for prompt in reflection.system_prompts)
    assert any("successful agent trajectories" in prompt for prompt in reflection.system_prompts)
    assert any(
        prompt.startswith("You will be given complete skill candidates")
        for prompt in reflection.system_prompts
    )


def test_official_skillopt_reflection_budget_stops_run(tmp_path) -> None:
    from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=SkillOptReflectionLLM(),
        score_fn=_score,
        budget=Budget(
            task_calls=2,
            reflection_calls=0,
            verify_calls=2,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-budget-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "seed prompt"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["reflection"] == 0
