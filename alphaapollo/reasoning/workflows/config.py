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
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools import INTERNAL_PYTHON_TOOL_ID, PUBLIC_TOOL_IDS

__all__ = [
    "CONFIG_VERSION",
    "DEFAULT_TEMPLATE_ANGLES",
    "EvaluationConfig",
    "PLAN_MODES",
    "RoleConfig",
    "ToolConfig",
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

# Plan modes (#160): the model proposes content, code owns structure. "vanilla" is
# the unchanged single propose->verify->revise run; "template" is a code-fixed
# N-branch + one-synthesis topology; "consensus" is N independent vanilla runs
# combined by a deterministic majority vote (no LLM judge); "dynamic" lets the model
# propose a plan as *data* which code validates (caps, references, acyclicity) and
# then executes -- a rejected plan never runs, so the model still owns no control flow.
PLAN_MODES = frozenset({"vanilla", "template", "consensus", "dynamic"})
_MAX_CONSENSUS_N = 32
# Hard ceiling on the dynamic plan's dependency depth. Depth is what turns a plan into
# a chain of sequential runs, so it is bounded independently of the task count.
_MAX_PLAN_DEPTH = 8

# Generic default branch angles for template mode. Code fixes the topology; these
# only specialize each branch's problem text.
DEFAULT_TEMPLATE_ANGLES = (
    "direct computation",
    "algebraic manipulation",
    "verification by estimation",
)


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
    plan_mode: str = "vanilla"
    consensus_n: int = 5
    template_angles: tuple[str, ...] = DEFAULT_TEMPLATE_ANGLES
    # Caps for plan_mode "dynamic". These are the code-owned bounds a model-proposed
    # plan is validated against; nothing a model emits can raise them.
    dynamic_max_agents: int = 8
    dynamic_max_depth: int = 2
    solver: RoleConfig = field(default_factory=RoleConfig)
    verifier: RoleConfig = field(default_factory=RoleConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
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
        if not isinstance(self.plan_mode, str) or self.plan_mode not in PLAN_MODES:
            raise WorkflowConfigError(
                f"unknown plan_mode {self.plan_mode!r}; expected one of {sorted(PLAN_MODES)}"
            )
        # Type-check before comparing: a float or bool passes the range test and then
        # detonates at ``range(consensus_n)`` inside the runner -- i.e. after a batch
        # has already started. Config time is the only honest place to fail.
        _bounded_int(self.consensus_n, "consensus_n", _MAX_CONSENSUS_N)
        # Same rule for the dynamic caps, and here the stakes are higher: these two
        # numbers ARE the ceiling a model-proposed plan is validated against, so a cap
        # that is silently a float (``8.0``) or a bool (``True`` == 1) is a cap that
        # does not mean what the config says it means.
        _bounded_int(self.dynamic_max_agents, "dynamic_max_agents", _MAX_CONSENSUS_N)
        _bounded_int(self.dynamic_max_depth, "dynamic_max_depth", _MAX_PLAN_DEPTH)
        # template_angles decides the branch count, so a Mapping must not slip through
        # and silently set it from the key count; a non-iterable must not escape as a
        # raw TypeError past the caller's WorkflowConfigError guard.
        if not isinstance(self.template_angles, (list, tuple)):
            raise WorkflowConfigError(
                "template_angles must be a list of non-empty strings, got "
                f"{type(self.template_angles).__name__}"
            )
        if not self.template_angles or not all(
            isinstance(angle, str) and angle.strip() for angle in self.template_angles
        ):
            raise WorkflowConfigError(
                "template_angles must be a non-empty list of non-empty strings"
            )
        if len(self.template_angles) > _MAX_CONSENSUS_N:
            raise WorkflowConfigError(
                f"template_angles must not exceed {_MAX_CONSENSUS_N} branches, "
                f"got {len(self.template_angles)}"
            )
        # Fail loud on the one footgun the honesty rule can't catch: a python_code
        # condition that grants no tools to any role runs a byte-identical experiment
        # to no_tool and reports an honest-looking delta of exactly zero.
        if "python_code" in self.evaluation.conditions and not (
            self.tools.solver or self.tools.verifier
        ):
            raise WorkflowConfigError(
                "the 'python_code' condition grants no tools to any role; "
                "add a tool to tools.solver and/or tools.verifier, "
                "or drop 'python_code' from evaluation.conditions"
            )


def _bounded_int(value: Any, name: str, upper: int) -> None:
    """Fail loud unless ``value`` is a true int in ``1..upper``.

    ``bool`` is excluded explicitly: it is a subclass of ``int``, so ``True`` would
    otherwise pass as a count of 1 and a cap of ``False`` would read as 0.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkflowConfigError(f"{name} must be an int, got {type(value).__name__}")
    if not 1 <= value <= upper:
        raise WorkflowConfigError(f"{name} must be between 1 and {upper}, got {value}")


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
    if "template_angles" in top:
        top["template_angles"] = _as_tuple(top["template_angles"])
    solver = _role(top.pop("solver", {}), "solver")
    verifier = _role(top.pop("verifier", {}), "verifier")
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
    # Plan-mode keys enter the digest only when they change the experiment. A default
    # ("vanilla") run must keep the exact pre-#160 digest so existing completed runs
    # still resume; likewise template ignores consensus_n and consensus ignores
    # template_angles, so an irrelevant knob never invalidates a cache.
    plan_mode = data.get("plan_mode", "vanilla")
    # The dynamic caps are inert for every other mode, and dropping them is what keeps
    # the pre-#160 vanilla digest byte-identical after these two fields were added.
    if plan_mode != "dynamic":
        data.pop("dynamic_max_agents", None)
        data.pop("dynamic_max_depth", None)
    if plan_mode == "vanilla":
        data.pop("plan_mode", None)
        data.pop("consensus_n", None)
        data.pop("template_angles", None)
    elif plan_mode == "template":
        data.pop("consensus_n", None)
    elif plan_mode == "consensus":
        data.pop("template_angles", None)
    elif plan_mode == "dynamic":
        data.pop("consensus_n", None)
        data.pop("template_angles", None)
    return data


def _load_yaml(text: str) -> Any:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise WorkflowConfigError("PyYAML is required to load .yaml configs") from exc
    return yaml.safe_load(text)
