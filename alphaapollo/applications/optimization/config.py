"""Load a provider-neutral AlphaHebe/AlphaApollo optimization composition."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from alphaapollo.workflows.config import RunConfig, compose_config_mapping, parse_run_config

_FIELDS = {"version", "mutable_role", "output_directory", "run", "search", "promotion", "alphahebe"}
_BINDING_FIELDS = {"dataset", "evaluator"}


@dataclass(frozen=True, slots=True)
class EvaluationBinding:
    """One explicit execution/evaluation authority bound to an artifact."""

    run_config: RunConfig
    evaluator_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_config, RunConfig):
            raise TypeError("run_config must be a RunConfig")
        if not isinstance(self.evaluator_id, str) or not self.evaluator_id.strip():
            raise ValueError("evaluator_id must be non-empty")


@dataclass(frozen=True, slots=True)
class AlphaHebeConfig:
    """Composition with separate public-search and protected-evaluation runs."""

    source: Path
    search: EvaluationBinding
    promotion: EvaluationBinding
    mutable_role: str
    output_directory: Path
    version: int = 2

    def __post_init__(self) -> None:
        if self.version != 2:
            raise ValueError("AlphaHebe config version must be 2")
        if not isinstance(self.source, Path):
            raise TypeError("source must be a Path")
        if not isinstance(self.search, EvaluationBinding):
            raise TypeError("search must be an EvaluationBinding")
        if not isinstance(self.promotion, EvaluationBinding):
            raise TypeError("promotion must be an EvaluationBinding")
        if not isinstance(self.mutable_role, str) or not self.mutable_role.strip():
            raise ValueError("mutable_role must be non-empty")
        if not isinstance(self.output_directory, Path):
            raise TypeError("output_directory must be a Path")

    @property
    def run_config(self) -> RunConfig:
        """Compatibility projection for integrations that only need the search run."""

        return self.search.run_config


def load_config(path: str | Path) -> AlphaHebeConfig:
    """Load common execution settings plus explicit search and promotion bindings."""

    source = Path(path).resolve()
    raw = compose_config_mapping(source)
    unknown = sorted(set(raw) - _FIELDS)
    if unknown:
        raise ValueError(f"unknown AlphaHebe config fields: {unknown}")
    missing = sorted(_FIELDS - set(raw))
    if missing:
        raise ValueError(f"missing AlphaHebe config fields: {missing}")
    version = raw["version"]
    if version != 2:
        raise ValueError("version must be 2")
    mutable_role = raw["mutable_role"]
    if not isinstance(mutable_role, str):
        raise TypeError("mutable_role must be a string")
    output_directory = _path(raw["output_directory"], source, "output_directory")
    run = raw["run"]
    if not isinstance(run, Mapping):
        raise TypeError("run must be a mapping")
    forbidden = sorted({"dataset", "output"}.intersection(run))
    if forbidden:
        raise ValueError(
            f"run fields belong to evaluation bindings and must be omitted: {forbidden}"
        )
    return AlphaHebeConfig(
        source=source,
        search=_binding(run, raw["search"], source, output_directory / "search"),
        promotion=_binding(run, raw["promotion"], source, output_directory / "promotion"),
        mutable_role=mutable_role,
        output_directory=output_directory,
        version=version,
    )


def with_output_directory(config: AlphaHebeConfig, directory: Path) -> AlphaHebeConfig:
    """Rebind generated outputs without changing either dataset or artifact identity."""

    resolved = directory.resolve()
    search = replace(
        config.search,
        run_config=replace(
            config.search.run_config,
            output=replace(config.search.run_config.output, directory=resolved / "search"),
        ),
    )
    promotion = replace(
        config.promotion,
        run_config=replace(
            config.promotion.run_config,
            output=replace(config.promotion.run_config.output, directory=resolved / "promotion"),
        ),
    )
    return replace(config, search=search, promotion=promotion, output_directory=resolved)


def _binding(
    run: Mapping[str, object],
    value: object,
    source: Path,
    output_directory: Path,
) -> EvaluationBinding:
    if not isinstance(value, Mapping):
        raise TypeError("search and promotion must be mappings")
    unknown = sorted(set(value) - _BINDING_FIELDS)
    missing = sorted(_BINDING_FIELDS - set(value))
    if unknown:
        raise ValueError(f"unknown evaluation binding fields: {unknown}")
    if missing:
        raise ValueError(f"missing evaluation binding fields: {missing}")
    dataset = value["dataset"]
    if not isinstance(dataset, Mapping):
        raise TypeError("evaluation binding dataset must be a mapping")
    evaluator_id = value["evaluator"]
    if not isinstance(evaluator_id, str):
        raise TypeError("evaluation binding evaluator must be a string")
    mapping = dict(run)
    mapping["dataset"] = dict(dataset)
    mapping["output"] = {"directory": str(output_directory), "format": "jsonl"}
    return EvaluationBinding(
        run_config=parse_run_config(mapping, base_dir=source.parent),
        evaluator_id=evaluator_id,
    )


def _path(value: object, source: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value)
    return (source.parent / path).resolve() if not path.is_absolute() else path.resolve()


__all__ = ["AlphaHebeConfig", "EvaluationBinding", "load_config", "with_output_directory"]
