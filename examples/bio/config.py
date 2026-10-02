"""Typed composition settings for runnable Bio experiments."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.bio.target_scoring import TargetScoringConfig
from alphaapollo.common.grader.bio import (
    BioGradingConfig,
    load_packaged_bio_grading_config,
)
from alphaapollo.data_preprocess.bio.perturbhd.contracts import DATASET_IDS
from alphaapollo.data_preprocess.bio.prepare_gene_discovery import (
    PHENOTYPE,
    SPLIT_COLUMN,
    GeneDiscoveryInputs,
    validate_gene_discovery_binding,
    validate_gene_discovery_dataset,
)
from alphaapollo.evolving.memory import MemoryMode
from alphaapollo.evolving.memory_profile import NAMED_PROFILES
from alphaapollo.workflows.config import compose_config_mapping

from .adaptive_vc import AdaptiveVCBudget
from .prompts import BioPromptConfig
from .tool_config import AnalysisToolConfig, validate_adaptive_tools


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
    prompts: BioPromptConfig = field(default_factory=BioPromptConfig.from_mapping)
    proposal_top_k: int | None = None

    @classmethod
    def from_mapping(cls, value: object) -> BioExperimentConfig:
        raw = _mapping(value, "Bio experiment config")
        _exact_keys(
            {key: item for key, item in raw.items() if key != "prompts"},
            {"task", "model", "tools", "grading"},
            "Bio experiment config",
        )
        task = _mapping(raw["task"], "Bio experiment task")
        model = _mapping(raw["model"], "Bio experiment model")
        _exact_keys(
            {key: item for key, item in task.items() if key != "proposal_top_k"},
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
        top_k = task.get("proposal_top_k")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError(
                "proposal_top_k must be positive or null (derive from evaluation budget)"
            )
        grading = load_packaged_bio_grading_config()
        if budget != grading.metrics.budget_fraction:
            raise ValueError("Bio task and grading budget fractions must match")
        return cls(
            task_type=task_type,
            rounds=rounds,
            proposal_budget_fraction=budget,
            model=model_name,
            reasoning_effort=reasoning,
            tool_ids=tuple(tools),
            grading=grading,
            prompts=BioPromptConfig.from_mapping(raw.get("prompts")),
            proposal_top_k=top_k,
        )


def load_bio_experiment_config(name: str) -> BioExperimentConfig:
    if name not in {"gene_discovery", "drug_discovery"}:
        raise ValueError("unknown packaged Bio experiment config")
    resource = importlib.resources.files("alphaapollo.configs").joinpath("bio", f"{name}.yaml")
    config = BioExperimentConfig.from_mapping(yaml.safe_load(resource.read_text(encoding="utf-8")))
    if config.task_type != name:
        raise ValueError("packaged Bio config name does not match task.type")
    return config


def _path(value: object, *, source: Path, where: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty path string")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (source.parent / path).resolve()


def _optional_path(value: object, *, source: Path, where: str) -> Path | None:
    return None if value is None else _path(value, source=source, where=where)


def _write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True, slots=True)
class GeneDiscoveryRunConfig:
    """Strict, resolved config for one Gene Discovery execution."""

    source: Path
    experiment: BioExperimentConfig
    inputs: GeneDiscoveryInputs
    inference_budget: AdaptiveVCBudget
    agent: str
    session_timeout_s: float
    memory_mode: MemoryMode
    memory_profile: str
    memory_cross_run: bool
    memory_backend: str | None
    memory_backend_config_path: Path | None
    analysis: AnalysisToolConfig | None = None
    target_scoring: TargetScoringConfig | None = None
    provider: str | None = None

    @classmethod
    def from_mapping(
        cls,
        value: object,
        *,
        source: str | Path,
        validate_inputs: bool = True,
    ) -> GeneDiscoveryRunConfig:
        source_path = Path(source).resolve()
        raw = _mapping(value, "Gene Discovery run config")
        _exact_keys(
            {key: item for key, item in raw.items() if key not in {"analysis", "target_scoring"}},
            {
                "version",
                "experiment",
                "inputs",
                "inference_budget",
                "runtime",
                "memory",
                "output",
            },
            "Gene Discovery run config",
        )
        if raw["version"] != 3:
            raise ValueError(
                "Gene Discovery run config version must be 3; "
                "task.rounds now counts all STATE calls including scout"
            )
        experiment = BioExperimentConfig.from_mapping(raw["experiment"])
        if experiment.task_type != "gene_discovery":
            raise ValueError("experiment task.type must be 'gene_discovery'")
        analysis = (
            AnalysisToolConfig.model_validate(raw["analysis"])
            if raw.get("analysis") is not None
            else None
        )
        validate_adaptive_tools(experiment.tool_ids, analysis)

        inputs = _mapping(raw["inputs"], "Gene Discovery inputs")
        _exact_keys(
            {
                key: value
                for key, value in inputs.items()
                if key not in {"phenotype", "split_column", "candidate_scope"}
            },
            {
                "state_model_dir",
                "state_model_binding",
                "dataset_id",
                "perturbhd_parquet",
                "gpu",
                "cells_per_perturbation",
            },
            "Gene Discovery inputs",
        )
        output = _mapping(raw["output"], "Gene Discovery output")
        _exact_keys(output, {"directory"}, "Gene Discovery output")
        gpu = inputs["gpu"]
        cells = inputs["cells_per_perturbation"]
        dataset_id = inputs["dataset_id"]
        if dataset_id not in DATASET_IDS:
            raise ValueError(f"inputs.dataset_id must be one of {list(DATASET_IDS)}")
        if not isinstance(gpu, str) or not gpu.strip():
            raise ValueError("inputs.gpu must be a non-empty string")
        if isinstance(cells, bool) or not isinstance(cells, int) or cells < 1:
            raise ValueError("inputs.cells_per_perturbation must be a positive integer")
        prepared_inputs = GeneDiscoveryInputs(
            state_model_dir=_path(
                inputs["state_model_dir"], source=source_path, where="inputs.state_model_dir"
            ),
            dataset_id=dataset_id,
            state_model_binding=_path(
                inputs["state_model_binding"],
                source=source_path,
                where="inputs.state_model_binding",
            ),
            perturbhd_parquet=_path(
                inputs["perturbhd_parquet"],
                source=source_path,
                where="inputs.perturbhd_parquet",
            ),
            run_dir=_path(output["directory"], source=source_path, where="output.directory"),
            gpu=gpu,
            cells_per_perturbation=cells,
            phenotype=inputs.get("phenotype", PHENOTYPE),
            split_column=inputs.get("split_column", SPLIT_COLUMN),
            candidate_scope=inputs.get("candidate_scope", "model_test"),
        )
        if prepared_inputs.candidate_scope not in {"model_test", "all_supported"}:
            raise ValueError("inputs.candidate_scope must be model_test or all_supported")
        for name in ("phenotype", "split_column"):
            value = getattr(prepared_inputs, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"inputs.{name} must be a non-empty string")
        inference_budget = _mapping(raw["inference_budget"], "Gene Discovery inference_budget")
        _exact_keys(
            {key: value for key, value in inference_budget.items() if key != "call_policy"},
            {
                "total_candidate_cells",
                "max_state_calls",
                "max_cells_per_candidate",
                "seed_schedule",
            },
            "Gene Discovery inference_budget",
        )
        seed_schedule = inference_budget["seed_schedule"]
        if isinstance(seed_schedule, (str, bytes)) or not isinstance(seed_schedule, Sequence):
            raise ValueError("inference_budget.seed_schedule must be a sequence")
        budget = AdaptiveVCBudget(
            total_candidate_cells=inference_budget["total_candidate_cells"],
            max_state_calls=inference_budget["max_state_calls"],
            max_cells_per_candidate=inference_budget["max_cells_per_candidate"],
            seed_schedule=tuple(seed_schedule),
            call_policy=inference_budget.get("call_policy", "exact"),
        )
        if budget.max_state_calls != experiment.rounds:
            raise ValueError(
                "inference_budget.max_state_calls must equal task.rounds "
                "(total STATE calls including scout)"
            )

        runtime = _mapping(raw["runtime"], "Gene Discovery runtime")
        _exact_keys(runtime, {"agent", "session"}, "Gene Discovery runtime")
        session = _mapping(runtime["session"], "Gene Discovery runtime.session")
        _exact_keys(
            {key: value for key, value in session.items() if key != "provider"},
            {"timeout_s"},
            "Gene Discovery runtime.session",
        )
        agent = runtime["agent"]
        timeout = session["timeout_s"]
        from alphaapollo.workflows.resources import validate_external_runtime_config

        from .agent import bio_external_runtime_config

        validate_external_runtime_config(
            bio_external_runtime_config(
                agent=agent,
                model=experiment.model,
                bridge=None,
                session_options={"thinking": experiment.reasoning_effort, **dict(session)},
            )
        )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("runtime.session.timeout_s must be a finite positive number")

        memory = _mapping(raw["memory"], "Gene Discovery memory")
        _exact_keys(
            memory,
            {"mode", "profile", "cross_run", "backend", "backend_config"},
            "Gene Discovery memory",
        )
        try:
            memory_mode = MemoryMode(memory["mode"])
        except (TypeError, ValueError) as exc:
            raise ValueError("memory.mode is unsupported") from exc
        profile = memory["profile"]
        cross_run = memory["cross_run"]
        backend = memory["backend"]
        if profile not in NAMED_PROFILES or profile == "off":
            raise ValueError("memory.profile must name an enabled profile")
        if not isinstance(cross_run, bool):
            raise ValueError("memory.cross_run must be a boolean")
        if backend is not None and (not isinstance(backend, str) or not backend.strip()):
            raise ValueError("memory.backend must be null or a non-empty string")
        backend_config_path = _optional_path(
            memory["backend_config"], source=source_path, where="memory.backend_config"
        )
        if memory_mode is MemoryMode.PERSISTENT and (
            backend is None or backend_config_path is None
        ):
            raise ValueError("persistent memory requires backend and backend_config")
        if memory_mode is not MemoryMode.PERSISTENT and (
            cross_run or backend is not None or backend_config_path is not None
        ):
            raise ValueError("cross_run, backend, and backend_config require persistent memory")
        if memory_mode is not MemoryMode.OFF:
            raise ValueError("adaptive Gene Discovery config requires memory.mode=off")

        config = cls(
            source=source_path,
            experiment=experiment,
            inputs=prepared_inputs,
            inference_budget=budget,
            agent=agent,
            provider=session.get("provider"),
            session_timeout_s=float(timeout),
            memory_mode=memory_mode,
            memory_profile=profile,
            memory_cross_run=cross_run,
            memory_backend=backend,
            memory_backend_config_path=backend_config_path,
            analysis=analysis,
            target_scoring=TargetScoringConfig.model_validate(raw["target_scoring"])
            if raw.get("target_scoring") is not None
            else None,
        )
        if validate_inputs:
            config.validate_input_paths()
        return config

    def validate_input_paths(self) -> None:
        for path, kind in (
            (self.inputs.state_model_dir, "directory"),
            (self.inputs.state_model_binding, "file"),
            (self.inputs.perturbhd_parquet, "file"),
        ):
            valid = path.is_dir() if kind == "directory" else path.is_file()
            if not valid:
                raise FileNotFoundError(f"required Gene Discovery {kind} is missing: {path}")
        binding = load_state_model_binding(self.inputs.state_model_binding)
        validate_gene_discovery_binding(binding, self.inputs.dataset_id)
        validate_gene_discovery_dataset(
            self.inputs.dataset_id,
            self.inputs.perturbhd_parquet,
        )
        checkpoint = self.inputs.state_model_dir / "checkpoints" / "best.ckpt"
        h5ad_files = (
            self.inputs.state_model_dir / "eval_best.ckpt" / "adata_pred.h5ad",
            self.inputs.state_model_dir / "eval_best.ckpt" / "adata_real.h5ad",
        )
        for model_file in (
            checkpoint,
            *h5ad_files,
        ):
            if not model_file.is_file():
                raise FileNotFoundError(f"required STATE model file is missing: {model_file}")
        for h5ad_file in h5ad_files:
            with h5ad_file.open("rb") as handle:
                if handle.read(8) != b"\x89HDF\r\n\x1a\n":
                    raise ValueError(f"STATE evaluation asset is not HDF5: {h5ad_file}")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != binding.checkpoint_sha256:
            raise ValueError("STATE checkpoint does not match state_model_binding")
        for path in (self.memory_backend_config_path,):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"configured Gene Discovery file is missing: {path}")

    def to_mapping(self) -> dict[str, Any]:
        grading_name = "bio_perturb_hd"
        return {
            "version": 3,
            "analysis": self.analysis.model_dump(mode="json") if self.analysis else None,
            "target_scoring": self.target_scoring.model_dump(mode="json")
            if self.target_scoring
            else None,
            "experiment": {
                "task": {
                    "type": self.experiment.task_type,
                    "rounds": self.experiment.rounds,
                    "proposal_top_k": self.experiment.proposal_top_k,
                    "proposal_budget_fraction": self.experiment.proposal_budget_fraction,
                },
                "model": {
                    "name": self.experiment.model,
                    "reasoning_effort": self.experiment.reasoning_effort,
                },
                "tools": list(self.experiment.tool_ids),
                "grading": grading_name,
                "prompts": self.experiment.prompts.to_mapping(),
            },
            "inputs": {
                "state_model_dir": str(self.inputs.state_model_dir),
                "state_model_binding": str(self.inputs.state_model_binding),
                "dataset_id": self.inputs.dataset_id,
                "phenotype": self.inputs.phenotype,
                "split_column": self.inputs.split_column,
                "perturbhd_parquet": str(self.inputs.perturbhd_parquet),
                "gpu": self.inputs.gpu,
                "cells_per_perturbation": self.inputs.cells_per_perturbation,
                "candidate_scope": self.inputs.candidate_scope,
            },
            "inference_budget": {
                "total_candidate_cells": self.inference_budget.total_candidate_cells,
                "max_state_calls": self.inference_budget.max_state_calls,
                "max_cells_per_candidate": self.inference_budget.max_cells_per_candidate,
                "seed_schedule": list(self.inference_budget.seed_schedule),
                "call_policy": self.inference_budget.call_policy,
            },
            "runtime": {
                "agent": self.agent,
                "session": {
                    "timeout_s": self.session_timeout_s,
                    **({"provider": self.provider} if self.provider is not None else {}),
                },
            },
            "memory": {
                "mode": self.memory_mode.value,
                "profile": self.memory_profile,
                "cross_run": self.memory_cross_run,
                "backend": self.memory_backend,
                "backend_config": (
                    str(self.memory_backend_config_path)
                    if self.memory_backend_config_path is not None
                    else None
                ),
            },
            "output": {"directory": str(self.inputs.run_dir)},
        }

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self.to_mapping(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def write_provenance(self) -> None:
        self.inputs.run_dir.mkdir(parents=True, exist_ok=True)
        _write_text(
            self.inputs.run_dir / "resolved-config.yaml",
            yaml.safe_dump(self.to_mapping(), sort_keys=False),
        )
        _write_text(self.inputs.run_dir / "config-digest.txt", f"{self.digest}\n")


def load_gene_discovery_run_config(
    path: str | Path,
    *,
    validate_inputs: bool = True,
) -> GeneDiscoveryRunConfig:
    source = Path(path).resolve()
    return GeneDiscoveryRunConfig.from_mapping(
        compose_config_mapping(source),
        source=source,
        validate_inputs=validate_inputs,
    )


__all__ = [
    "BioExperimentConfig",
    "GeneDiscoveryRunConfig",
    "load_bio_experiment_config",
    "load_gene_discovery_run_config",
]
