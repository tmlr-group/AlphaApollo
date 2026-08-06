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

"""Versioned ``WorkflowConfig`` for the two-day VanillaWorkflow slice.

One config file describes the whole run: the workflow kind, the Solver and
Verifier backends/prompts, the round budget, the tool permissions per role, the
output directory, and the batch-evaluation block. The *same* VanillaWorkflow runs
``no_tool`` and ``python_code`` by configuration alone -- the condition selects
which tools each role's Environment exposes; nothing in the workflow changes.

Loading is fail-loud: an unknown version, an unknown key, or an unknown backend is
an error, never a silent default. This is the reshaped, narrowed successor to the
config loader explored on the workflow-engine branch -- it drops the general DAG
plan (a #154 non-goal) and keeps only the vanilla shape.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

__all__ = [
    "CONFIG_VERSION",
    "EvaluationConfig",
    "Lean4Config",
    "RoleConfig",
    "ToolConfig",
    "VerifierConfig",
    "WorkflowConfig",
    "WorkflowConfigError",
    "config_digest",
    "load_config",
    "parse_config",
    "read_config_mapping",
]

CONFIG_VERSION = 1
_KINDS = frozenset({"vanilla"})
_BACKENDS = frozenset({"fake", "openai_compatible"})
_CONDITIONS = frozenset({"no_tool", "python_code"})
_VERIFIER_KINDS = frozenset({"lean4", "llm_as_judge"})


class WorkflowConfigError(ValueError):
    """A workflow config is malformed, unknown-versioned, or has unknown keys."""


@dataclass(frozen=True, slots=True)
class RoleConfig:
    """Backend + decoding + prompt for one role (Solver or Verifier)."""

    backend: str = "fake"
    model: str = "local"
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.6
    max_tokens: int = 4096
    max_turns: int = 6
    # Per-request client timeout for a real backend. A verbose thinking model under
    # batch concurrency can spend several minutes per call, so the default (300s in
    # the OpenAI client) is too short and every call would time out. Sized generously.
    request_timeout_s: float = 900.0
    system_prompt: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in _BACKENDS:
            raise WorkflowConfigError(
                f"unknown backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        if self.backend == "openai_compatible" and not (self.base_url or "").strip():
            raise WorkflowConfigError("openai_compatible backend requires base_url")
        if self.max_turns < 1:
            raise WorkflowConfigError("max_turns must be at least one")
        if self.max_tokens < 1:
            raise WorkflowConfigError("max_tokens must be at least one")
        if self.request_timeout_s <= 0:
            raise WorkflowConfigError("request_timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class Lean4Config:
    """Operator-owned Lean compiler/sandbox configuration."""

    image: str = "alphaapollo-lean:v4.24.0"
    command: tuple[str, ...] = ("lake", "env", "lean")
    workdir: str = "/workspace"
    timeout_s: float = 300.0
    proof_placeholder: str = "{{proof}}"
    # Formal proofs can be much longer than boxed-answer completions. Keep a
    # small amount of headroom inside Qwen3.5's 262,144-token context window.
    solver_max_tokens: int = 256_000

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image.strip():
            raise WorkflowConfigError("verifier.lean4.image must be non-empty")
        if not self.command or any(
            not isinstance(item, str) or not item.strip() for item in self.command
        ):
            raise WorkflowConfigError("verifier.lean4.command must contain non-empty strings")
        if not isinstance(self.workdir, str) or not self.workdir.strip():
            raise WorkflowConfigError("verifier.lean4.workdir must be non-empty")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise WorkflowConfigError("verifier.lean4.timeout_s must be a finite positive number")
        if not isinstance(self.proof_placeholder, str) or not self.proof_placeholder:
            raise WorkflowConfigError("verifier.lean4.proof_placeholder must be non-empty")
        if (
            isinstance(self.solver_max_tokens, bool)
            or not isinstance(self.solver_max_tokens, int)
            or self.solver_max_tokens < 1
        ):
            raise WorkflowConfigError("verifier.lean4.solver_max_tokens must be a positive integer")


@dataclass(frozen=True, slots=True)
class VerifierConfig(RoleConfig):
    """Select either the existing LLM judge or deterministic Lean4 checking.

    LLM fields stay flat for backward-compatible version-1 configs.  Lean-specific
    settings live under ``lean4`` and are ignored unless ``kind == 'lean4'``.
    """

    kind: str = "llm_as_judge"
    lean4: Lean4Config = field(default_factory=Lean4Config)

    def __post_init__(self) -> None:
        RoleConfig.__post_init__(self)
        if self.kind not in _VERIFIER_KINDS:
            raise WorkflowConfigError(
                f"unknown verifier kind {self.kind!r}; expected one of {sorted(_VERIFIER_KINDS)}"
            )


@dataclass(frozen=True, slots=True)
class ToolConfig:
    """Which tools each role may use, and the per-episode tool-call bound.

    ``max_tool_calls`` bounds one Environment episode. The active tool set for a
    run is chosen by the *condition* (``no_tool`` grants none, ``python_code``
    grants ``python_code`` to whichever roles list it here), so both conditions
    read from the same config.
    """

    # Default grants python_code to both roles so a bare config's default
    # python_code condition is a real experiment (see the fail-loud check in
    # WorkflowConfig). The no_tool condition ignores these grants.
    solver: tuple[str, ...] = ("python_code",)
    verifier: tuple[str, ...] = ("python_code",)
    max_tool_calls: int = 4
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        for name in (*self.solver, *self.verifier):
            if name != "python_code":
                raise WorkflowConfigError(
                    f"unknown tool {name!r}; the two-day slice supports only 'python_code'"
                )
        if self.max_tool_calls < 1:
            raise WorkflowConfigError("max_tool_calls must be at least one")
        if self.timeout_s <= 0:
            raise WorkflowConfigError("tools.timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """The batch matrix: dataset, conditions, samples, seeds, concurrency."""

    dataset: str = "aime2024_30"
    conditions: tuple[str, ...] = ("no_tool", "python_code")
    k: int = 32
    seed_base: int = 0
    limit: int | None = None
    concurrency: int = 8

    def __post_init__(self) -> None:
        if not self.conditions:
            raise WorkflowConfigError("evaluation.conditions must be non-empty")
        for condition in self.conditions:
            if condition not in _CONDITIONS:
                raise WorkflowConfigError(
                    f"unknown condition {condition!r}; expected {sorted(_CONDITIONS)}"
                )
        if self.k < 1:
            raise WorkflowConfigError("evaluation.k must be at least one")
        if self.concurrency < 1:
            raise WorkflowConfigError("evaluation.concurrency must be at least one")
        if self.limit is not None and self.limit < 0:
            raise WorkflowConfigError("evaluation.limit must be non-negative")


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """The whole two-day run described in one versioned object."""

    version: int = CONFIG_VERSION
    kind: str = "vanilla"
    max_rounds: int = 2
    output_dir: str = "runs/vanilla"
    solver: RoleConfig = field(default_factory=RoleConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        # Source compatibility for callers that constructed WorkflowConfig with the
        # pre-Lean RoleConfig directly. Parsed configs already produce VerifierConfig.
        if isinstance(self.verifier, RoleConfig) and not isinstance(self.verifier, VerifierConfig):
            object.__setattr__(self, "verifier", VerifierConfig(**asdict(self.verifier)))
        if not isinstance(self.verifier, VerifierConfig):
            raise WorkflowConfigError("verifier must be a VerifierConfig")
        if self.version != CONFIG_VERSION:
            raise WorkflowConfigError(
                f"unsupported config version {self.version!r}; expected {CONFIG_VERSION}"
            )
        if self.kind not in _KINDS:
            raise WorkflowConfigError(
                f"unknown workflow kind {self.kind!r}; expected {sorted(_KINDS)}"
            )
        if self.max_rounds < 1:
            raise WorkflowConfigError("max_rounds must be at least one")
        # Fail loud on the one footgun the honesty rule can't catch: a python_code
        # condition that grants no tools to any role runs a byte-identical experiment
        # to no_tool and reports an honest-looking delta of exactly zero.
        solver_has_tools = bool(self.tools.solver)
        verifier_has_tools = self.verifier.kind == "llm_as_judge" and bool(self.tools.verifier)
        if "python_code" in self.evaluation.conditions and not (
            solver_has_tools or verifier_has_tools
        ):
            raise WorkflowConfigError(
                "the 'python_code' condition grants no tools to any role; "
                "Lean4 verifier tool grants are ineffective; "
                "add python_code to tools.solver (or to tools.verifier when "
                "verifier.kind is 'llm_as_judge'), "
                "or drop 'python_code' from evaluation.conditions"
            )


def read_config_mapping(path: str | Path) -> dict[str, Any]:
    """Read a JSON/YAML config file into a plain mapping (no validation yet)."""

    text = Path(path).read_text(encoding="utf-8")
    suffix = Path(path).suffix.lower()
    raw = _load_yaml(text) if suffix in {".yaml", ".yml"} else json.loads(text)
    if not isinstance(raw, Mapping):
        raise WorkflowConfigError("config root must be a mapping")
    return dict(raw)


def load_config(path: str | Path) -> WorkflowConfig:
    """Load and validate a JSON or YAML workflow config from disk."""

    return parse_config(read_config_mapping(path))


def parse_config(raw: Mapping[str, Any]) -> WorkflowConfig:
    """Build a validated ``WorkflowConfig`` from a plain mapping, fail-loud."""

    top = dict(raw)
    solver = _role(top.pop("solver", {}), "solver")
    verifier = _verifier(top.pop("verifier", {}))
    tools = _tools(top.pop("tools", {}))
    evaluation = _evaluation(top.pop("evaluation", {}))
    _reject_unknown(top, WorkflowConfig, where="config")
    return WorkflowConfig(
        solver=solver,
        verifier=verifier,
        tools=tools,
        evaluation=evaluation,
        **top,
    )


def config_digest(config: WorkflowConfig) -> str:
    """Stable content hash of a config, for run provenance."""

    payload = json.dumps(_to_jsonable(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _role(raw: Any, where: str) -> RoleConfig:
    data = _mapping(raw, where)
    _reject_unknown(data, RoleConfig, where=where)
    return RoleConfig(**data)


def _verifier(raw: Any) -> VerifierConfig:
    data = _mapping(raw, "verifier")
    lean4 = _lean4(data.pop("lean4", {}))
    _reject_unknown(data, VerifierConfig, where="verifier")
    return VerifierConfig(lean4=lean4, **data)


def _lean4(raw: Any) -> Lean4Config:
    data = _mapping(raw, "verifier.lean4")
    if "command" in data:
        data["command"] = _as_tuple(data["command"])
    _reject_unknown(data, Lean4Config, where="verifier.lean4")
    return Lean4Config(**data)


def _tools(raw: Any) -> ToolConfig:
    data = _mapping(raw, "tools")
    for key in ("solver", "verifier"):
        if key in data:
            data[key] = _as_tuple(data[key])
    _reject_unknown(data, ToolConfig, where="tools")
    return ToolConfig(**data)


def _evaluation(raw: Any) -> EvaluationConfig:
    data = _mapping(raw, "evaluation")
    if "conditions" in data:
        data["conditions"] = _as_tuple(data["conditions"])
    _reject_unknown(data, EvaluationConfig, where="evaluation")
    return EvaluationConfig(**data)


def _as_tuple(value: Any) -> Any:
    # A single ``--set tools.solver=python_code`` arrives as a bare string; wrap it so
    # it is not iterated character by character. Lists become tuples; other types are
    # left for the dataclass validator to reject.
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(value)
    return value


def _mapping(raw: Any, where: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise WorkflowConfigError(f"{where} must be a mapping")
    return dict(raw)


def _reject_unknown(data: Mapping[str, Any], cls: type, *, where: str) -> None:
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise WorkflowConfigError(f"unknown {where} keys: {sorted(unknown)}")


def _to_jsonable(config: WorkflowConfig) -> dict[str, Any]:
    data = asdict(config)
    # config_digest is the run's *experiment identity* and its resume key. It must
    # depend only on what changes the result, not on infra or scheduling knobs:
    #   - api_key / base_url: infra endpoints (a rotated key or a different vLLM port
    #     is the same experiment; also lets sharded multi-instance runs share a digest);
    #   - evaluation.concurrency / limit: scheduling only -- changing how many cells run
    #     in parallel, or running a prefix, must not invalidate the completed cells'
    #     cached results.
    for role in ("solver", "verifier"):
        data[role].pop("api_key", None)
        data[role].pop("base_url", None)
    data["evaluation"].pop("concurrency", None)
    data["evaluation"].pop("limit", None)
    return data


def _load_yaml(text: str) -> Any:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise WorkflowConfigError("PyYAML is required to load .yaml configs") from exc
    return yaml.safe_load(text)
