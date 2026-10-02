"""Typed composition settings for runnable Bio experiments."""

from __future__ import annotations

import importlib.resources
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from alphaapollo.common.grader.bio import (
    BioGradingConfig,
    load_packaged_bio_grading_config,
)


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], where: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{where} must contain exactly {sorted(expected)}")


@dataclass(frozen=True, slots=True)
class BioExperimentConfig:
    task_type: str
    rounds: int
    proposal_budget_fraction: float
    model: str
    reasoning_effort: str
    tool_ids: tuple[str, ...]
    grading: BioGradingConfig

    @classmethod
    def from_mapping(cls, value: object) -> BioExperimentConfig:
        raw = _mapping(value, "Bio experiment config")
        _exact_keys(raw, {"task", "model", "tools", "grading"}, "Bio experiment config")
        task = _mapping(raw["task"], "Bio experiment task")
        model = _mapping(raw["model"], "Bio experiment model")
        _exact_keys(
            task,
            {"type", "rounds", "proposal_budget_fraction"},
            "Bio experiment task",
        )
        _exact_keys(model, {"name", "reasoning_effort"}, "Bio experiment model")
        task_type = task["type"]
        rounds = task["rounds"]
        budget = task["proposal_budget_fraction"]
        model_name = model["name"]
        reasoning = model["reasoning_effort"]
        tools = raw["tools"]
        grading_name = raw["grading"]
        if not isinstance(task_type, str) or not task_type:
            raise ValueError("Bio experiment task.type must be non-empty")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds <= 0:
            raise ValueError("Bio experiment task.rounds must be a positive integer")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)):
            raise ValueError("Bio experiment proposal budget must be a real number")
        budget = float(budget)
        if not 0.0 < budget <= 1.0:
            raise ValueError("Bio experiment proposal budget must be in (0, 1]")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Bio experiment model.name must be non-empty")
        if not isinstance(reasoning, str) or not reasoning:
            raise ValueError("Bio experiment model.reasoning_effort must be non-empty")
        if (
            isinstance(tools, (str, bytes))
            or not isinstance(tools, Sequence)
            or not tools
            or any(not isinstance(tool, str) or not tool for tool in tools)
            or len(set(tools)) != len(tools)
        ):
            raise ValueError("Bio experiment tools must be unique non-empty strings")
        if grading_name != "bio_perturb_hd":
            raise ValueError("Bio experiment grading must be 'bio_perturb_hd'")
        grading = load_packaged_bio_grading_config()
        if budget != grading.metrics.budget_fraction:
            raise ValueError("Bio task and grading budget fractions must match")
        if rounds + 1 > grading.validation_max_calls:
            raise ValueError("Bio grading validation budget cannot cover the configured rounds")
        return cls(
            task_type=task_type,
            rounds=rounds,
            proposal_budget_fraction=budget,
            model=model_name,
            reasoning_effort=reasoning,
            tool_ids=tuple(tools),
            grading=grading,
        )


def load_bio_experiment_config(name: str) -> BioExperimentConfig:
    if name not in {"gene_discovery", "drug_discovery"}:
        raise ValueError("unknown packaged Bio experiment config")
    resource = importlib.resources.files("alphaapollo.configs").joinpath("bio", f"{name}.yaml")
    config = BioExperimentConfig.from_mapping(yaml.safe_load(resource.read_text(encoding="utf-8")))
    if config.task_type != name:
        raise ValueError("packaged Bio config name does not match task.type")
    return config


__all__ = ["BioExperimentConfig", "load_bio_experiment_config"]
