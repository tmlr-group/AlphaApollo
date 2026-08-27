"""Discover and register trusted, repository-owned Math examples."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    get_custom_verifier_factory,
    register_custom_verifier,
)
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.data import load_prepared_inputs

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MATH_ROOT = REPOSITORY_ROOT / "examples" / "math"
_TASK_MANIFEST = "task.json"
_MANIFEST_KEYS = frozenset({"version", "name", "replay_bundle"})
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

MathVerifierFactory = Callable[[Mapping[str, Any]], Verifier]


@dataclass(frozen=True, slots=True)
class MathTask:
    """One convention-discovered Math Workflow and its derived runtime identity."""

    name: str
    root: Path
    input_id: str
    verifier_key: str
    verifier_name: str
    bundle: str

    @property
    def directory(self) -> str:
        return self.root.name

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def publish_path(self) -> Path:
        return REPOSITORY_ROOT / "demo" / "bundles" / "math" / self.bundle / "run-data.js"


def discover_math_tasks(root: Path = MATH_ROOT) -> dict[str, MathTask]:
    """Load opted-in task manifests without importing task implementation code."""

    root = root.resolve()
    tasks: dict[str, MathTask] = {}
    for candidate in sorted(root.glob(f"*/{_TASK_MANIFEST}")):
        manifest_path = candidate.resolve()
        if manifest_path.parent.parent != root:
            raise ValueError(f"Math task manifest escapes the trusted root: {candidate}")
        task = _load_math_task(manifest_path)
        if task.name in tasks:
            raise ValueError(f"duplicate Math task name {task.name!r}")
        tasks[task.name] = task
    if not tasks:
        raise ValueError(f"no Math task manifests found below {root}")
    return tasks


def _load_math_task(manifest_path: Path) -> MathTask:
    task_root = manifest_path.parent.resolve()
    directory = task_root.name
    if not directory.isidentifier():
        raise ValueError(f"Math task directory must be a Python identifier: {directory!r}")

    manifest = _read_manifest(manifest_path)
    name = _manifest_string(manifest, "name", manifest_path)
    expected_name = directory.replace("_", "-")
    if name != expected_name or _SLUG.fullmatch(name) is None:
        raise ValueError(
            f"Math task {manifest_path} name must be the directory slug {expected_name!r}"
        )
    bundle = _manifest_string(manifest, "replay_bundle", manifest_path)
    if Path(bundle).name != bundle or _SLUG.fullmatch(bundle) is None:
        raise ValueError(f"Math task {manifest_path} replay_bundle must be a safe slug")

    required = ("config.yaml", "workflow.yaml", "verifier.py", "problem.py")
    missing = [relative for relative in required if not (task_root / relative).is_file()]
    if missing:
        raise ValueError(f"Math task {name!r} is missing required files: {missing}")

    config = parse_run_config(
        compose_config_mapping(task_root / "config.yaml"),
        base_dir=task_root,
    )
    inputs = load_prepared_inputs(config)
    if len(inputs) != 1:
        raise ValueError(f"Math task {name!r} must declare exactly one workflow input")

    custom_verifiers = [
        (key, resource) for key, resource in config.verifiers.items() if resource.type == "custom"
    ]
    if len(config.verifiers) != 1 or len(custom_verifiers) != 1:
        raise ValueError(f"Math task {name!r} must declare exactly one custom Verifier")
    verifier_key, verifier = custom_verifiers[0]
    verifier_name = verifier.options.get("name")
    expected_verifier_name = f"math.{directory}"
    if verifier_name != expected_verifier_name:
        raise ValueError(
            f"Math task {name!r} custom Verifier name must be {expected_verifier_name!r}"
        )
    return MathTask(
        name=name,
        root=task_root,
        input_id=inputs[0].input_id,
        verifier_key=verifier_key,
        verifier_name=expected_verifier_name,
        bundle=bundle,
    )


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read Math task manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Math task manifest {path} must contain a JSON object")
    unknown = set(value) - _MANIFEST_KEYS
    missing = _MANIFEST_KEYS - set(value)
    if unknown or missing:
        raise ValueError(
            f"Math task manifest {path} has missing keys {sorted(missing)} "
            f"and unknown keys {sorted(unknown)}"
        )
    if value["version"] != 1:
        raise ValueError(f"Math task manifest {path} version must be 1")
    return value


def _manifest_string(manifest: Mapping[str, Any], key: str, path: Path) -> str:
    value = manifest[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Math task manifest {path} field {key!r} must be a non-empty string")
    return value


def _load_callable(module_name: str, symbol: str) -> Callable[..., Any]:
    module = importlib.import_module(module_name)
    value = getattr(module, symbol, None)
    if not callable(value):
        raise TypeError(f"{module_name}.{symbol} must be callable")
    return value


def _verifier_factory(task: MathTask) -> MathVerifierFactory:
    def create(config: Mapping[str, Any]) -> Verifier:
        factory = _load_callable(f"examples.math.{task.directory}.verifier", "create_verifier")
        verifier = factory(dict(config))
        if not isinstance(verifier, Verifier):
            raise TypeError(
                f"Math Verifier factory {task.verifier_name!r} returned {type(verifier)!r}"
            )
        return verifier

    return create


def write_math_replay(task: MathTask, payload: dict[str, Any], path: Path) -> None:
    """Render a task replay through the task package's fixed problem-module contract."""

    writer = _load_callable(f"examples.math.{task.directory}.problem", "write_demo_javascript")
    writer(payload, path)


TASKS = discover_math_tasks()
MATH_VERIFIERS: dict[str, MathVerifierFactory] = {
    task.verifier_name: _verifier_factory(task) for task in TASKS.values()
}


def register_math_verifiers() -> None:
    """Register every discovered Math implementation without masking a conflicting owner."""

    available = set(available_custom_verifiers())
    for name, factory in MATH_VERIFIERS.items():
        if name not in available:
            register_custom_verifier(name, factory)
            continue
        if get_custom_verifier_factory(name) is not factory:
            raise ValueError(f"custom Verifier {name!r} is registered by another factory")
