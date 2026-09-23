"""Register the Math Verifiers owned by runnable examples and benchmark adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    get_custom_verifier_factory,
    register_custom_verifier,
)
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.records import WorkflowInput

if TYPE_CHECKING:
    from examples.math.evaluation_config import EvaluationConfig

MathVerifierFactory = Callable[[Mapping[str, Any]], Verifier]
CatalogLoader = Callable[[Mapping[str, Any]], tuple[WorkflowInput, ...]]

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Benchmark:
    """One supported external benchmark and its canonical native recipe."""

    name: str
    verifier_name: str
    config_path: Path
    _loader: CatalogLoader = field(repr=False)

    def load_catalog(self, options: Mapping[str, Any]) -> tuple[WorkflowInput, ...]:
        if not isinstance(options, Mapping):
            raise TypeError("benchmark catalog options must be a mapping")
        return self._loader(options)


def _required_path(options: Mapping[str, Any], name: str, benchmark: str) -> Path:
    value = options.get(name)
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"{benchmark} catalog requires verifier option {name!r}")
    return Path(value).expanduser().resolve()


def _horizon_catalog(options: Mapping[str, Any]) -> tuple[WorkflowInput, ...]:
    from examples.math.horizon_math.problem import load_tasks
    from examples.math.horizon_math.qualification import load_qualification

    root = _required_path(options, "upstream_root", "horizon_math")
    tasks = load_tasks(root)
    qualification = load_qualification(root)
    identities = tuple((row["task_index"], row["task_id"]) for row in qualification)
    expected = tuple((index, task.input_id) for index, task in enumerate(tasks))
    if identities != expected:
        raise ConfigError("HorizonMath qualification does not match the loaded catalog order")
    return tasks


def _ale_bench_catalog(options: Mapping[str, Any]) -> tuple[WorkflowInput, ...]:
    from examples.math.ale_bench.problem import load_catalog

    if options.get("lite_version", False) is not False:
        raise ConfigError(
            "unified ALE-Bench evaluation requires the canonical full problem_ids.txt catalog"
        )
    data_dir = _required_path(options, "data_dir", "ale_bench")
    return load_catalog(data_dir, catalog_filename="problem_ids.txt")


def _algotune_catalog(options: Mapping[str, Any]) -> tuple[WorkflowInput, ...]:
    from examples.math.algotune.problem import load_tasks

    root = _required_path(options, "upstream_root", "algotune")
    return load_tasks(root)


BENCHMARKS: dict[str, Benchmark] = {
    benchmark.name: benchmark
    for benchmark in (
        Benchmark(
            name="horizon_math",
            verifier_name="math.horizon_math",
            config_path=REPOSITORY_ROOT / "examples" / "math" / "horizon_math" / "config.yaml",
            _loader=_horizon_catalog,
        ),
        Benchmark(
            name="ale_bench",
            verifier_name="math.ale_bench",
            config_path=REPOSITORY_ROOT / "examples" / "math" / "ale_bench" / "config.yaml",
            _loader=_ale_bench_catalog,
        ),
        Benchmark(
            name="algotune",
            verifier_name="math.algotune",
            config_path=REPOSITORY_ROOT / "examples" / "math" / "algotune" / "config.yaml",
            _loader=_algotune_catalog,
        ),
    )
}


def select_tasks(config: EvaluationConfig, catalog: Sequence[WorkflowInput]) -> tuple[int, ...]:
    """Resolve a validated selector to zero-based catalog IDs."""

    tasks = tuple(catalog)
    if not tasks:
        raise ConfigError("benchmark catalog must not be empty")
    official_ids: list[str] = []
    for index, task in enumerate(tasks):
        if not isinstance(task, WorkflowInput):
            raise TypeError(f"catalog[{index}] must be a WorkflowInput")
        if task.metadata.get("benchmark") != config.benchmark:
            raise ConfigError(
                f"catalog task {task.input_id!r} does not belong to {config.benchmark!r}"
            )
        official_ids.append(task.input_id)
    if len(set(official_ids)) != len(official_ids):
        raise ConfigError("benchmark catalog contains duplicate official task IDs")
    if config.tasks is None:
        raise ConfigError("task selection is required unless --list-tasks is used")
    if not isinstance(config.tasks, Mapping):
        raise ConfigError("evaluation.tasks must be a mapping")

    mode = config.tasks.get("mode")
    if mode == "all":
        if "ids" in config.tasks or "official_ids" in config.tasks:
            raise ConfigError("evaluation.tasks mode 'all' cannot include ids or official_ids")
        return tuple(range(len(tasks)))
    if mode != "subset":
        raise ConfigError("evaluation.tasks.mode must be 'subset' or 'all'")
    selectors = [name for name in ("ids", "official_ids") if name in config.tasks]
    if len(selectors) != 1:
        raise ConfigError(
            "evaluation.tasks mode 'subset' requires exactly one of ids or official_ids"
        )
    if selectors[0] == "ids":
        raw_selected = config.tasks["ids"]
        if isinstance(raw_selected, (str, bytes)) or not isinstance(raw_selected, Sequence):
            raise ConfigError("evaluation.tasks.ids must be a list")
        if not raw_selected:
            raise ConfigError("evaluation.tasks.ids must not be empty")
        selected: list[int] = []
        for index, value in enumerate(raw_selected):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"evaluation.tasks.ids[{index}] must be a non-negative integer")
            selected.append(value)
        if len(set(selected)) != len(selected):
            raise ConfigError("evaluation.tasks.ids contains duplicate values")
        invalid = [value for value in selected if value >= len(tasks)]
        if invalid:
            raise ConfigError(
                f"task IDs out of range for {config.benchmark!r}: {invalid}; "
                f"valid range is 0..{len(tasks) - 1}"
            )
        return tuple(selected)

    raw_requested = config.tasks.get("official_ids")
    if isinstance(raw_requested, (str, bytes)) or not isinstance(raw_requested, Sequence):
        raise ConfigError("evaluation.tasks.official_ids must be a list")
    if not raw_requested:
        raise ConfigError("evaluation.tasks.official_ids must not be empty")
    requested: list[str] = []
    for index, value in enumerate(raw_requested):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"evaluation.tasks.official_ids[{index}] must be a non-empty string")
        requested.append(value.strip())
    if len(set(requested)) != len(requested):
        raise ConfigError("evaluation.tasks.official_ids contains duplicate values")
    by_official = {official_id: index for index, official_id in enumerate(official_ids)}
    unknown = [value for value in requested if value not in by_official]
    if unknown:
        raise ConfigError(f"unknown official task IDs for {config.benchmark!r}: {unknown}")
    return tuple(by_official[value] for value in requested)


def catalog_rows(catalog: Sequence[WorkflowInput]) -> list[dict[str, int | str]]:
    """Project the catalog onto the public numeric-to-official ID mapping."""

    tasks = tuple(catalog)
    if not tasks:
        raise ConfigError("benchmark catalog must not be empty")
    rows: list[dict[str, int | str]] = []
    seen: set[str] = set()
    for task_id, task in enumerate(tasks):
        if not isinstance(task, WorkflowInput):
            raise TypeError(f"catalog[{task_id}] must be a WorkflowInput")
        if task.input_id in seen:
            raise ConfigError("benchmark catalog contains duplicate official task IDs")
        seen.add(task.input_id)
        rows.append({"task_id": task_id, "official_task_id": task.input_id})
    return rows


def _steiner(config: Mapping[str, Any]) -> Verifier:
    from examples.math.steiner.verifier import create_verifier

    return create_verifier(dict(config))


def _robot_routing(config: Mapping[str, Any]) -> Verifier:
    from examples.math.robot_routing.verifier import create_verifier

    return create_verifier(dict(config))


def _non_obtuse_mesh(config: Mapping[str, Any]) -> Verifier:
    from examples.math.non_obtuse_mesh.verifier import create_verifier

    return create_verifier(dict(config))


def _jobshop(config: Mapping[str, Any]) -> Verifier:
    from examples.math.jobshop.verifier import create_verifier

    return create_verifier(dict(config))


def _horizon_math(config: Mapping[str, Any]) -> Verifier:
    from examples.math.horizon_math.verifier import create_verifier

    return create_verifier(dict(config))


def _cgal_remeshing(config: Mapping[str, Any]) -> Verifier:
    from examples.math.cgal_remeshing.verifier import create_verifier

    return create_verifier(dict(config))


def _ale_bench(config: Mapping[str, Any]) -> Verifier:
    from examples.math.ale_bench.unified_verifier import create_verifier

    return create_verifier(dict(config))


def _matlab_topology(config: Mapping[str, Any]) -> Verifier:
    from examples.math.matlab_topology.verifier import create_verifier

    return create_verifier(dict(config))


def _ale_bench_feedback(config: Mapping[str, Any]) -> Verifier:
    from examples.math.ale_bench.unified_verifier import create_verifier

    raw = dict(config)
    configured = raw.setdefault("mode", "iterative")
    if configured != "iterative":
        raise ValueError("legacy math.ale_bench_feedback requires mode 'iterative'")
    return create_verifier(raw)


def _algotune(config: Mapping[str, Any]) -> Verifier:
    from examples.math.algotune.verifier import create_verifier

    return create_verifier(dict(config))


def _sage_spectral(config: Mapping[str, Any]) -> Verifier:
    from examples.math.sage_spectral.verifier import create_verifier

    return create_verifier(dict(config))


def _knot_simplification(config: Mapping[str, Any]) -> Verifier:
    from examples.math.knot_simplification.verifier import create_verifier

    return create_verifier(dict(config))


MATH_VERIFIERS: dict[str, MathVerifierFactory] = {
    "math.steiner": _steiner,
    "math.robot_routing": _robot_routing,
    "math.non_obtuse_mesh": _non_obtuse_mesh,
    "math.jobshop": _jobshop,
    "math.horizon_math": _horizon_math,
    "math.ale_bench": _ale_bench,
    "math.ale_bench_feedback": _ale_bench_feedback,
    "math.algotune": _algotune,
    "math.cgal_remeshing": _cgal_remeshing,
    "math.matlab_topology": _matlab_topology,
    "math.sage_spectral": _sage_spectral,
    "math.knot_simplification": _knot_simplification,
}


def register_math_verifiers() -> None:
    """Register every Math implementation without masking a conflicting owner."""

    available = set(available_custom_verifiers())
    for name, factory in MATH_VERIFIERS.items():
        if name not in available:
            register_custom_verifier(name, factory)
            continue
        if get_custom_verifier_factory(name) is not factory:
            raise ValueError(f"custom Verifier {name!r} is registered by another factory")
