"""Resolved Bio instructions, shared by configured and programmatic entry points."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from importlib import resources
from typing import Any

import yaml

from alphaapollo.prompts import PromptSpec


@dataclass(frozen=True)
class BioPromptConfig:
    system: str
    user_template: str
    evidence_only_instruction: str
    aggregate_feedback_instruction: str
    adaptive_tool_instruction: str
    fixed_tool_instruction: str
    agent_only_instruction: str

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Bio prompts.{field.name} must be a non-empty string")
        expected = {
            "instruction",
            "memory_contract",
            "scratchpad_contract",
            "output_contract",
            "payload",
        }
        if self.spec.variables["user_template"] != expected:
            raise ValueError(f"Bio prompts.user_template must use exactly {sorted(expected)}")

    @property
    def spec(self) -> PromptSpec:
        return PromptSpec(
            prompt_ref="bio.ranking",
            version=1,
            system=self.system,
            user_template=self.user_template,
        )

    @classmethod
    def from_mapping(cls, overrides: object = None) -> BioPromptConfig:
        resource = resources.files("alphaapollo.configs").joinpath("domains", "bio", "prompts.yaml")
        defaults = yaml.safe_load(resource.read_text(encoding="utf-8"))
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ValueError("Bio prompts must be a mapping")
            unknown = set(overrides) - {field.name for field in fields(cls)}
            if unknown:
                raise ValueError(f"unknown Bio prompts keys: {sorted(unknown)}")
            defaults.update(overrides)
        return cls(**defaults)

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)
