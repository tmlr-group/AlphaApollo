"""Lazy optimizer registry; optional packages are imported only after matching."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from alphahebe.methods.capabilities import OptimizerCapabilities


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    name: str
    loader: str
    capabilities: OptimizerCapabilities

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be non-empty")
        if not isinstance(self.loader, str):
            raise TypeError("loader must be a string")
        parts = self.loader.split(":")
        if len(parts) != 2 or any(not part or part != part.strip() for part in parts):
            raise ValueError("loader must use 'module:attribute' syntax")
        if not isinstance(self.capabilities, OptimizerCapabilities):
            raise TypeError("capabilities must be OptimizerCapabilities")

    def load(self, *, artifact_kind: str, media_type: str) -> Any:
        self.capabilities.require(artifact_kind=artifact_kind, media_type=media_type)
        module_name, _, attribute = self.loader.partition(":")
        return getattr(import_module(module_name), attribute)


class OptimizerRegistry:
    def __init__(self, specs: tuple[OptimizerSpec, ...] = ()) -> None:
        self._specs: dict[str, OptimizerSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: OptimizerSpec) -> None:
        if not isinstance(spec, OptimizerSpec):
            raise TypeError("spec must be an OptimizerSpec")
        if spec.name in self._specs:
            raise ValueError(f"optimizer {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def resolve(self, name: str, *, artifact_kind: str, media_type: str) -> Any:
        try:
            spec = self._specs[name]
        except KeyError as exc:
            raise ValueError(f"unknown optimizer {name!r}") from exc
        return spec.load(artifact_kind=artifact_kind, media_type=media_type)


def builtin_optimizer_specs() -> tuple[OptimizerSpec, ...]:
    text = frozenset({"text/plain"})
    return (
        OptimizerSpec(
            "gepa",
            "alphahebe.methods.gepa.engine:optimize_text",
            OptimizerCapabilities(frozenset({"prompt"}), text, accepts_diagnostic_feedback=True),
        ),
        OptimizerSpec(
            "textgrad",
            "alphahebe.methods.textgrad.optimizer:optimize_text",
            OptimizerCapabilities(frozenset({"prompt"}), text, accepts_diagnostic_feedback=True),
        ),
        OptimizerSpec(
            "skillopt",
            "alphahebe.methods.skillopt.optimizer:optimize_text",
            OptimizerCapabilities(
                frozenset({"prompt", "skill"}),
                text,
                accepts_diagnostic_feedback=True,
            ),
        ),
        OptimizerSpec(
            "optimize_anything",
            "alphahebe.methods.frontends.optimize_anything:optimize_anything",
            OptimizerCapabilities(
                frozenset({"prompt", "workflow", "skill"}),
                text,
                supports_multi_component=True,
                accepts_diagnostic_feedback=True,
            ),
        ),
    )


__all__ = ["OptimizerRegistry", "OptimizerSpec", "builtin_optimizer_specs"]
