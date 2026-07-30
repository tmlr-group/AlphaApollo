# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Versioned, backend-neutral configuration for :mod:`common.environment`."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from alphaapollo.schema.json_value import require_json_value


class EnvironmentConfigError(ValueError):
    """Raised when an Environment config file cannot be decoded or validated."""


class SandboxSelection(BaseModel):
    """Opaque sandbox request forwarded to an injected executor factory.

    Environment validates and snapshots the selection, but deliberately does not
    import or construct a concrete Docker, Podman, or subprocess backend.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    profile: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("sandbox kind must be non-empty")
        return value

    @field_validator("profile")
    @classmethod
    def _validate_profile(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("sandbox profile must be non-empty when provided")
        return value

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        require_json_value(value, path="$.sandbox.options")
        return value


class EnvironmentToolConfig(BaseModel):
    """Enable one registered canonical tool and select its execution route."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
    )

    tool_id: str = Field(alias="id")
    executor: str = "default"
    enabled: bool = True
    sandbox: SandboxSelection | None = None

    @field_validator("tool_id", "executor")
    @classmethod
    def _validate_identifier(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("tool id and executor must be non-empty")
        return value


class EnvironmentConfig(BaseModel):
    """Complete configuration owned by one Environment instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    tools: tuple[EnvironmentToolConfig, ...] = ()
    sandbox: SandboxSelection | None = None
    execution_mode: str = "default"
    max_steps: int | None = None
    tool_timeout_s: float | None = None

    @field_validator("execution_mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("execution_mode must be non-empty")
        return value

    @field_validator("max_steps")
    @classmethod
    def _validate_max_steps(cls, value: int | None) -> int | None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError("max_steps must be a positive integer when provided")
        return value

    @field_validator("tool_timeout_s")
    @classmethod
    def _validate_timeout(cls, value: float | None) -> float | None:
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("tool_timeout_s must be finite and positive when provided")
        return value

    @model_validator(mode="after")
    def _unique_enabled_tools(self) -> EnvironmentConfig:
        enabled = [tool.tool_id for tool in self.tools if tool.enabled]
        if len(enabled) != len(set(enabled)):
            raise ValueError("enabled tool ids must be unique")
        return self

    def enabled_tools(self) -> tuple[EnvironmentToolConfig, ...]:
        return tuple(tool for tool in self.tools if tool.enabled)

    def sandbox_for(self, tool: EnvironmentToolConfig) -> SandboxSelection | None:
        return tool.sandbox or self.sandbox

    def snapshot(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible config snapshot for trajectory."""
        return self.model_dump(mode="json", by_alias=True)


def load_environment_config(
    source: str | Path | Mapping[str, Any],
    *,
    format: Literal["json", "yaml"] | None = None,
) -> EnvironmentConfig:
    """Load an Environment config from a mapping, JSON, YAML, or a file path.

    A top-level ``environment`` wrapper is accepted so the same file can also
    contain Workflow-owned configuration.
    """

    if isinstance(source, Mapping):
        return _validate_mapping(source)

    path = Path(source)
    if path.exists():
        text = path.read_text(encoding="utf-8")
        selected_format = format or _format_from_suffix(path)
    else:
        text = str(source)
        selected_format = format or _detect_text_format(text)

    try:
        if selected_format == "json":
            decoded = json.loads(text)
        elif selected_format == "yaml":
            try:
                import yaml
            except ImportError as exc:
                raise EnvironmentConfigError(
                    "YAML config requires the PyYAML package"
                ) from exc
            decoded = yaml.safe_load(text)
        else:
            raise EnvironmentConfigError(f"unsupported config format: {selected_format}")
    except EnvironmentConfigError:
        raise
    except Exception as exc:
        raise EnvironmentConfigError(
            f"failed to decode Environment {selected_format} config"
        ) from exc

    if not isinstance(decoded, Mapping):
        raise EnvironmentConfigError("Environment config must decode to an object")
    return _validate_mapping(decoded)


def _validate_mapping(value: Mapping[str, Any]) -> EnvironmentConfig:
    candidate = value.get("environment", value)
    if not isinstance(candidate, Mapping):
        raise EnvironmentConfigError("environment must be an object")
    try:
        return EnvironmentConfig.model_validate(dict(candidate))
    except Exception as exc:
        raise EnvironmentConfigError("invalid Environment config") from exc


def _format_from_suffix(path: Path) -> Literal["json", "yaml"]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    raise EnvironmentConfigError(
        f"cannot infer Environment config format from suffix {suffix!r}"
    )


def _detect_text_format(text: str) -> Literal["json", "yaml"]:
    return "json" if text.lstrip().startswith(("{", "[")) else "yaml"


__all__ = [
    "EnvironmentConfig",
    "EnvironmentConfigError",
    "EnvironmentToolConfig",
    "SandboxSelection",
    "load_environment_config",
]
