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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools import INTERNAL_PYTHON_TOOL_ID, PUBLIC_TOOL_IDS

__all__ = [
    "CONFIG_VERSION",
    "ENSEMBLE_COMBINES",
    "EnsembleConfig",
    "AgentSpec",
    "EvaluationConfig",
    "FEEDBACK_CONDITIONS",
    "feedback_mode_for_condition",
    "Lean4Config",
    "RoleConfig",
    "RetryPolicy",
    "ToolConfig",
    "VerifierConfig",
    "WORKFLOW_MODES",
    "WORKFLOW_PRESETS",
    "WorkflowConfig",
    "WorkflowConfigError",
    "WorkflowSpec",
    "config_digest",
    "load_config",
    "parse_config",
    "public_tools_for",
    "read_config_mapping",
    "runtime_tools_for",
]

CONFIG_VERSION = 1
_KINDS = frozenset({"vanilla"})
_BACKENDS = frozenset({"fake", "openai_compatible"})
_CONDITIONS = frozenset(
    {
        "no_tool",
        "python_code",
        "python_code_generic_feedback",
        "python_code_missing_feedback",
    }
)
FEEDBACK_CONDITIONS = frozenset(
    {"python_code", "python_code_generic_feedback", "python_code_missing_feedback"}
)


def feedback_mode_for_condition(condition: str) -> str:
    """Resolve an evaluation condition to its model-visible feedback arm."""
    if condition == "python_code_generic_feedback":
        return "generic"
    if condition == "python_code_missing_feedback":
        return "missing"
    if condition == "python_code":
        return "differentiated"
    if condition == "no_tool":
        return "differentiated"
    raise WorkflowConfigError(f"unknown condition {condition!r}; expected {sorted(_CONDITIONS)}")


_VERIFIER_KINDS = frozenset({"lean4", "llm_as_judge"})

# Workflow modes (#160): the mode names WHO WROTE the workflow, not its shape.
#   preset -- shipped with the code; pick one by name ("single" is the unchanged
#             propose->verify->revise run, "ensemble" is N independent branches
#             plus one combine step).
#   custom -- the user writes the topology (an `agents:` list); a later slice.
#   auto   -- the model proposes the topology and code validates/caps it; a
#             later slice.
# Only `preset` ships here, but the vocabulary is fixed now so a config written
# today parses identically when the other two modes arrive.
WORKFLOW_MODES = frozenset({"preset", "custom", "auto"})
WORKFLOW_PRESETS = frozenset({"single", "ensemble"})
ENSEMBLE_COMBINES = frozenset({"vote", "synthesis"})
_MAX_ENSEMBLE_N = 32
MAX_CUSTOM_NODES = 32
MAX_CUSTOM_DEPTH = 8
MAX_RETRY_ITERATIONS = 5
_AGENT_ROLES = frozenset({"solver", "verifier", "synthesis"})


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
    # Formal proofs may need a larger budget than boxed-answer completions, but a
    # universal 256k default can exceed a backend's context window once the prompt
    # is included. Preserve solver.max_tokens unless the operator explicitly opts
    # into a Lean-specific override.
    solver_max_tokens: int | None = None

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
        if self.solver_max_tokens is not None and (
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
    grants the listed tools to whichever roles list them), so both conditions
    read from the same config.

    A grant names either ``python_code`` -- the internal v2 tag path -- or a
    public tool from :data:`PUBLIC_TOOL_IDS`. A public grant is what makes the
    role's schema reach the model as an OpenAI-compatible structured tool call
    (#143 M3-Z); it never enables the tag path, and the tag path never sends a
    schema. A role granted only ``python_code`` therefore behaves exactly as it
    did before structured calls existed.
    """

    # Default grants python_code to both roles so a bare config's default
    # python_code condition is a real experiment (see the fail-loud check in
    # WorkflowConfig). The no_tool condition ignores these grants.
    solver: tuple[str, ...] = ("python_code",)
    verifier: tuple[str, ...] = ("python_code",)
    max_tool_calls: int = 4
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        allowed = {"python_code", *PUBLIC_TOOL_IDS}
        for name in (*self.solver, *self.verifier):
            if name not in allowed:
                raise WorkflowConfigError(
                    f"unknown tool {name!r}; expected one of {sorted(allowed)}"
                )
        if self.max_tool_calls < 1:
            raise WorkflowConfigError("max_tool_calls must be at least one")
        if self.timeout_s <= 0:
            raise WorkflowConfigError("tools.timeout_s must be positive")

    def public_tools(self, role: str) -> tuple[str, ...]:
        """Return the public tool ids granted to ``role``, in catalog order."""
        granted = set(self.solver if role == "solver" else self.verifier)
        return tuple(tool_id for tool_id in PUBLIC_TOOL_IDS if tool_id in granted)

    def runtime_tools(self, role: str) -> tuple[str, ...]:
        """Return the canonical execution ids granted to ``role``.

        ``python_code`` is a config-level compatibility name; ingress normalizes it
        to the internal ``python`` tool id before authorization.
        """
        granted = self.solver if role == "solver" else self.verifier
        internal = (INTERNAL_PYTHON_TOOL_ID,) if "python_code" in granted else ()
        return internal + self.public_tools(role)


def public_tools_for(granted: Sequence[str]) -> tuple[str, ...]:
    """Return public tool ids in catalog order for one node's grant."""
    granted_set = set(granted)
    return tuple(tool_id for tool_id in PUBLIC_TOOL_IDS if tool_id in granted_set)


def runtime_tools_for(granted: Sequence[str]) -> tuple[str, ...]:
    """Return canonical execution ids for one node's grant."""
    internal = (INTERNAL_PYTHON_TOOL_ID,) if "python_code" in granted else ()
    return internal + public_tools_for(granted)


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
class EnsembleConfig:
    """The `ensemble` preset: N independent branches + one combine step.

    ``angles`` optionally specializes each branch's *problem text* with a solving
    angle; when set, the branch count is ``len(angles)`` and ``n`` is ignored
    (and excluded from the digest). ``combine`` decides the final answer:
    ``vote`` is the deterministic majority vote (no LLM judge), ``synthesis`` is
    exactly one LLM step over the branch results.
    """

    n: int = 5
    angles: tuple[str, ...] = ()
    combine: str = "vote"

    def __post_init__(self) -> None:
        # Type-check before comparing: a float or bool passes the range test and then
        # detonates at ``range(n)`` inside the runner -- i.e. after a batch has
        # already started. Config time is the only honest place to fail.
        if isinstance(self.n, bool) or not isinstance(self.n, int):
            raise WorkflowConfigError(f"ensemble.n must be an int, got {type(self.n).__name__}")
        if not 1 <= self.n <= _MAX_ENSEMBLE_N:
            raise WorkflowConfigError(
                f"ensemble.n must be between 1 and {_MAX_ENSEMBLE_N}, got {self.n}"
            )
        # angles decides the branch count when present, so a Mapping must not slip
        # through and silently set it from the key count; a non-iterable must not
        # escape as a raw TypeError past the caller's WorkflowConfigError guard.
        if not isinstance(self.angles, (list, tuple)):
            raise WorkflowConfigError(
                "ensemble.angles must be a list of non-empty strings, got "
                f"{type(self.angles).__name__}"
            )
        if not all(isinstance(angle, str) and angle.strip() for angle in self.angles):
            raise WorkflowConfigError("ensemble.angles must contain only non-empty strings")
        if len(self.angles) > _MAX_ENSEMBLE_N:
            raise WorkflowConfigError(
                f"ensemble.angles must not exceed {_MAX_ENSEMBLE_N} branches, "
                f"got {len(self.angles)}"
            )
        if self.combine not in ENSEMBLE_COMBINES:
            raise WorkflowConfigError(
                f"unknown ensemble.combine {self.combine!r}; "
                f"expected one of {sorted(ENSEMBLE_COMBINES)}"
            )

    def branch_count(self) -> int:
        """Branch count decided by code before any model output exists."""
        return len(self.angles) or self.n


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded replay requested by a verifier node after a FAIL verdict."""

    retry: tuple[str, ...]
    max_iterations: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.retry, (list, tuple)) or not self.retry:
            raise WorkflowConfigError("on_fail.retry must be a non-empty list of node ids")
        if not all(isinstance(node_id, str) and node_id.strip() for node_id in self.retry):
            raise WorkflowConfigError("on_fail.retry entries must be node ids")
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            raise WorkflowConfigError("on_fail.max_iterations must be an int")
        if not 1 <= self.max_iterations <= MAX_RETRY_ITERATIONS:
            raise WorkflowConfigError(
                f"on_fail.max_iterations must be between 1 and {MAX_RETRY_ITERATIONS}"
            )


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """One node in a user-authored ``custom`` workflow."""

    id: str
    role: str
    depends_on: tuple[str, ...] = ()
    model: str | None = None
    system_prompt: str | None = None
    tools: tuple[str, ...] | None = None
    task: str = ""
    on_fail: RetryPolicy | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise WorkflowConfigError("agent id must be a non-empty string")
        if self.role not in _AGENT_ROLES:
            raise WorkflowConfigError(
                f"agent {self.id!r}: unknown role {self.role!r}; expected {sorted(_AGENT_ROLES)}"
            )
        if not isinstance(self.depends_on, (list, tuple)) or not all(
            isinstance(dep, str) and dep.strip() for dep in self.depends_on
        ):
            raise WorkflowConfigError(f"agent {self.id!r}: depends_on must be a list of ids")
        if self.tools is not None and not isinstance(self.tools, (list, tuple)):
            raise WorkflowConfigError(f"agent {self.id!r}: tools must be a list or omitted")
        allowed_tools = {"python_code", *PUBLIC_TOOL_IDS}
        for tool in self.tools or ():
            if tool not in allowed_tools:
                raise WorkflowConfigError(
                    f"agent {self.id!r}: unknown tool {tool!r}; "
                    f"expected one of {sorted(allowed_tools)}"
                )
        for name in ("model", "system_prompt"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise WorkflowConfigError(f"agent {self.id!r}: {name} must be a string")
        if not isinstance(self.task, str):
            raise WorkflowConfigError(f"agent {self.id!r}: task must be a string")
        if self.on_fail is not None:
            if self.role != "verifier":
                raise WorkflowConfigError(
                    f"agent {self.id!r}: on_fail is only meaningful on a verifier node"
                )
            if not isinstance(self.on_fail, RetryPolicy):
                raise WorkflowConfigError(f"agent {self.id!r}: on_fail must be a mapping")


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    """Which workflow runs, named by WHO WROTE it.

    ``mode: preset`` picks a shipped workflow by name: ``single`` (one
    propose->verify->revise run -- the default, byte-identical to the pre-#160
    behaviour) or ``ensemble`` (see :class:`EnsembleConfig`). ``mode: custom``
    runs the user-written ``agents:`` topology (validated and executed by
    ``workflows.graph``); ``mode: auto`` has the model propose a topology that
    code validates against ``max_agents``/``max_depth`` and executes, falling
    back to a single run when the proposal cannot be repaired.
    """

    mode: str = "preset"
    preset: str = "single"
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    agents: tuple[AgentSpec, ...] = ()
    max_agents: int = 8
    max_depth: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in WORKFLOW_MODES:
            raise WorkflowConfigError(
                f"unknown workflow.mode {self.mode!r}; expected one of {sorted(WORKFLOW_MODES)}"
            )
        if not isinstance(self.preset, str) or self.preset not in WORKFLOW_PRESETS:
            raise WorkflowConfigError(
                f"unknown workflow.preset {self.preset!r}; "
                f"expected one of {sorted(WORKFLOW_PRESETS)}"
            )
        if not isinstance(self.agents, tuple) or any(
            not isinstance(agent, AgentSpec) for agent in self.agents
        ):
            raise WorkflowConfigError("workflow.agents must be a list of agent mappings")
        if self.mode == "custom" and not self.agents:
            raise WorkflowConfigError("workflow.mode 'custom' requires workflow.agents")
        if self.mode != "custom" and self.agents:
            raise WorkflowConfigError(
                f"workflow.agents is only used by mode 'custom', not {self.mode!r}"
            )
        if len(self.agents) > MAX_CUSTOM_NODES:
            raise WorkflowConfigError(f"workflow.agents must not exceed {MAX_CUSTOM_NODES} nodes")
        for name, value, maximum in (
            ("max_agents", self.max_agents, MAX_CUSTOM_NODES),
            ("max_depth", self.max_depth, MAX_CUSTOM_DEPTH),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise WorkflowConfigError(f"workflow.{name} must be an int")
            if not 1 <= value <= maximum:
                raise WorkflowConfigError(f"workflow.{name} must be between 1 and {maximum}")
        if self.mode != "auto" and (self.max_agents != 8 or self.max_depth != 2):
            raise WorkflowConfigError("workflow.max_agents/max_depth are only used by mode 'auto'")


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """The whole two-day run described in one versioned object."""

    version: int = CONFIG_VERSION
    kind: str = "vanilla"
    max_rounds: int = 2
    output_dir: str = "runs/vanilla"
    workflow: WorkflowSpec = field(default_factory=WorkflowSpec)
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
        # Preserve the existing generic tool-condition behavior: ``python_code``
        # may activate public structured tools even when the compatibility tag is
        # not granted, but it must still activate at least one effective role.
        solver_has_tools = bool(self.tools.solver)
        verifier_has_tools = self.verifier.kind == "llm_as_judge" and bool(self.tools.verifier)
        if "python_code" in self.evaluation.conditions and not (
            solver_has_tools or verifier_has_tools
        ):
            raise WorkflowConfigError(
                "the 'python_code' condition grants no tools to any role; "
                "Lean4 verifier tool grants are ineffective; "
                "add a tool to tools.solver (or to tools.verifier when "
                "verifier.kind is 'llm_as_judge'), "
                "or drop 'python_code' from evaluation.conditions"
            )

        # The redacted #170 controls are specifically Python experiments. Public
        # tools alone would make generic/missing feedback arms misleading.
        redacted_feedback_conditions = {
            "python_code_generic_feedback",
            "python_code_missing_feedback",
        }.intersection(self.evaluation.conditions)
        solver_has_python = "python_code" in self.tools.solver
        verifier_has_python = (
            self.verifier.kind == "llm_as_judge" and "python_code" in self.tools.verifier
        )
        if redacted_feedback_conditions and not (solver_has_python or verifier_has_python):
            raise WorkflowConfigError(
                "the Python feedback condition set grants no Python tool to an effective role; "
                f"active conditions: {sorted(redacted_feedback_conditions)}; "
                "add 'python_code' to tools.solver (or to tools.verifier when "
                "verifier.kind is 'llm_as_judge'), "
                "or drop the Python feedback conditions from evaluation.conditions"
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
    workflow = _workflow(top.pop("workflow", {}))
    solver = _role(top.pop("solver", {}), "solver")
    verifier = _verifier(top.pop("verifier", {}))
    tools = _tools(top.pop("tools", {}))
    evaluation = _evaluation(top.pop("evaluation", {}))
    _reject_unknown(top, WorkflowConfig, where="config")
    return WorkflowConfig(
        workflow=workflow,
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


def _workflow(raw: Any) -> WorkflowSpec:
    data = _mapping(raw, "workflow")
    mode = data.get("mode", "preset")
    if mode != "preset" and ({"preset", "ensemble"} & set(data)):
        raise WorkflowConfigError("workflow.preset/ensemble are only used by mode 'preset'")
    if "agents" in data:
        data["agents"] = _agents(data["agents"])
    if "ensemble" in data:
        # An ensemble block under any other preset would silently never run; the
        # config would look like a 5-branch vote while executing a single run.
        if data.get("preset") != "ensemble":
            raise WorkflowConfigError(
                "workflow.ensemble is only used by preset 'ensemble', "
                f"but preset is {data.get('preset', 'single')!r}"
            )
        ensemble = _mapping(data["ensemble"], "workflow.ensemble")
        if "angles" in ensemble:
            ensemble["angles"] = _as_tuple(ensemble["angles"])
        _reject_unknown(ensemble, EnsembleConfig, where="workflow.ensemble")
        data["ensemble"] = EnsembleConfig(**ensemble)
    _reject_unknown(data, WorkflowSpec, where="workflow")
    return WorkflowSpec(**data)


def _agents(raw: Any) -> tuple[AgentSpec, ...]:
    if not isinstance(raw, (list, tuple)):
        raise WorkflowConfigError("workflow.agents must be a list of agent mappings")
    specs: list[AgentSpec] = []
    for index, entry in enumerate(raw):
        data = _mapping(entry, f"workflow.agents[{index}]")
        _reject_unknown(data, AgentSpec, where=f"workflow.agents[{index}]")
        missing = [key for key in ("id", "role") if key not in data]
        if missing:
            raise WorkflowConfigError(
                f"workflow.agents[{index}] is missing required key(s): {', '.join(missing)}"
            )
        if "depends_on" in data:
            data["depends_on"] = _as_tuple(data["depends_on"])
        if "tools" in data and data["tools"] is not None:
            data["tools"] = _as_tuple(data["tools"])
        if data.get("on_fail") is not None:
            policy = _mapping(data["on_fail"], f"workflow.agents[{index}].on_fail")
            _reject_unknown(policy, RetryPolicy, where=f"workflow.agents[{index}].on_fail")
            if "retry" in policy:
                policy["retry"] = _as_tuple(policy["retry"])
            data["on_fail"] = RetryPolicy(**policy)
        specs.append(AgentSpec(**data))
    return tuple(specs)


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
    # ``llm_as_judge`` is the backward-compatible verifier default. Its kind tag
    # and dormant Lean settings do not change behavior, so omit them to preserve
    # the pre-Lean experiment identity and existing resume caches.
    verifier = data["verifier"]
    if verifier.get("kind") == "llm_as_judge":
        verifier.pop("kind", None)
        verifier.pop("lean4", None)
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
    # The workflow block enters the digest only when it changes the experiment. A
    # default (preset:single) run must keep the exact pre-#160 digest so existing
    # completed runs still resume; and since `angles` decides the branch count when
    # present, `n` is then an irrelevant knob that must never invalidate a cache.
    workflow = data.get("workflow", {})
    if workflow.get("mode") == "preset" and workflow.get("preset") == "single":
        data.pop("workflow", None)
    elif workflow.get("mode") == "preset":
        workflow.pop("agents", None)
        workflow.pop("max_agents", None)
        workflow.pop("max_depth", None)
        if workflow.get("ensemble", {}).get("angles"):
            workflow["ensemble"].pop("n", None)
    elif workflow.get("mode") == "custom":
        workflow.pop("preset", None)
        workflow.pop("ensemble", None)
        workflow.pop("max_agents", None)
        workflow.pop("max_depth", None)
    elif workflow.get("mode") == "auto":
        workflow.pop("preset", None)
        workflow.pop("ensemble", None)
        workflow.pop("agents", None)
    return data


def _load_yaml(text: str) -> Any:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise WorkflowConfigError("PyYAML is required to load .yaml configs") from exc
    return yaml.safe_load(text)
