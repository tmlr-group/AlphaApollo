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

"""Composition root: turn a ``WorkflowConfig`` + condition into a VanillaWorkflow.

This is the only place that knows how to translate config strings into concrete
objects -- backends, Environments, runtimes, prompts. The workflow itself stays
policy-only and object-injected. The no-tool and Python feedback conditions are
realized here purely from config: a role gets a tool Environment only when a
Python condition is active and that role lists ``python_code`` in its permissions;
otherwise it gets a minimal text Environment.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.common.environment import (
    AgentEnvironment,
    AgentRuntimeEnvironmentAdapter,
    GatewayToolBridge,
    ToolBridge,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import ExecutionRuntime, ToolGateway
from alphaapollo.common.execution.protocols import ExecutionContext, ToolExecutor
from alphaapollo.common.execution.tools import get_tool_spec
from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.runtimes.agent_runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.runtimes.alphaapollo_runtime import AlphaApolloAgentRuntime
from alphaapollo.reasoning.runtimes.environments import PythonToolEnvironment, TextEnvironment
from alphaapollo.reasoning.verifier.lean4 import (
    Lean4Runner,
    Lean4SourceBuilder,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
)
from alphaapollo.reasoning.workflows.config import (
    FEEDBACK_CONDITIONS,
    RoleConfig,
    WorkflowConfig,
    config_digest,
    feedback_mode_for_condition,
    public_tools_for,
    runtime_tools_for,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor, ScriptedBackend
from alphaapollo.reasoning.workflows.runtime_events import emit_model_turns, emit_tool_events
from alphaapollo.reasoning.workflows.vanilla import VanillaWorkflow

__all__ = [
    "RoleRuntime",
    "ToolBridgeFactory",
    "ToolExecutorFactory",
    "backend_for_role",
    "build_role_runtime",
    "build_vanilla_workflow",
]

# A factory so Solver and Verifier get independent executor/bridge state.
ToolExecutorFactory = Callable[[], ToolExecutor]
ToolBridgeFactory = Callable[[], ToolBridge]

# Matched-condition prompts (#158): the no_tool and all Python feedback conditions share
# one identical BASE prompt, and Python conditions only append one availability sentence.
# No prompt wording changes across the feedback ablation. A run may still override the
# whole prompt via config.<role>.system_prompt.
_SOLVER_BASE = (
    "You are a careful mathematician. Solve the problem step by step and put the "
    "final answer in \\boxed{...}. Only the boxed value is graded."
)
_SOLVER_TOOL_SUFFIX = (
    " You may also run Python by emitting a <python_code>...</python_code> block; its "
    "result returns as <tool_response>...</tool_response> and you then continue before "
    "giving the boxed answer."
)
_LEAN4_SOLVER_BASE = (
    "You are completing a trusted Lean 4 theorem template. The theorem statement is "
    "fixed by the verifier; only fill the configured proof placeholder. Return exactly "
    "one labelled Lean4 code block containing only the proof term, in this form:\n"
    "```lean4\nby\n  aesop\n```\n"
    "The example shows the required output format only; solve the supplied theorem. "
    "Do not include analysis, explanation, imports, declarations, the theorem statement, "
    "text outside the fence, or additional code fences. Do not use sorry, admit, axioms, "
    "opaque declarations, unsafe escapes, or warning-setting overrides."
)
_VERIFIER_BASE = (
    "You are a rigorous verifier. Check whether the candidate solution's final answer "
    "is correct and its reasoning is sound. Do not solve from scratch unless needed to "
    "check. End your reply with a line 'VERDICT: PASS' or 'VERDICT: FAIL'. On FAIL, add "
    "one 'FEEDBACK: <specific issue>' line."
)
_VERIFIER_TOOL_SUFFIX = (
    " You may also run Python by emitting a <python_code>...</python_code> block; its "
    "result returns as <tool_response>...</tool_response> and you then continue."
)

_SOLVER_NOTOOL = _SOLVER_BASE
_SOLVER_TOOL = _SOLVER_BASE + _SOLVER_TOOL_SUFFIX
_VERIFIER_NOTOOL = _VERIFIER_BASE
_VERIFIER_TOOL = _VERIFIER_BASE + _VERIFIER_TOOL_SUFFIX

_DEFAULT_FAKE_SOLVER = "Working through it.\n\\boxed{0}"
_DEFAULT_FAKE_VERIFIER = "Checked the solution.\nVERDICT: PASS"

_ROLES = ("solver", "verifier")


@dataclass(frozen=True, slots=True)
class RoleRuntime:
    """One role's assembled runtime plus the facts the caller cannot re-derive.

    ``system_prompt`` is the *resolved* prompt (config override, else the
    condition-matched default), because the caller has to record it and hand it to
    the runtime. ``env_records_tools`` says whether this role's Environment already
    writes tool events to the store, so exactly one layer emits each tool round-trip.
    """

    runtime: AgentRuntime
    system_prompt: str
    has_tools: bool
    env_records_tools: bool


def build_role_runtime(
    config: WorkflowConfig,
    *,
    role: str,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    branch_id: str = "main",
    seed: int | None = None,
    backend: GenerationBackend | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    tools: tuple[str, ...] | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> RoleRuntime:
    """Assemble ONE role's runtime, optionally overriding model / prompt / tools.

    This is the seam ``build_vanilla_workflow`` is built from, exposed so a caller
    that composes roles into some other topology (the agent graph of #160 A4, where
    a verifier is its own DAG node rather than a step inside every branch) reuses the
    exact backend / Environment / tool wiring instead of reimplementing it.

    ``model``, ``system_prompt`` and ``tools`` are per-call overrides of the role's
    config: ``None`` inherits ``config.<role>``, and ``tools`` inherits
    ``config.tools.<role>`` (pass ``()`` for an explicit "no tools" grant). Whatever
    the grant says, a role only gets a tool Environment under a Python feedback
    condition -- the condition still owns tool availability, exactly as in vanilla.
    """

    if role not in _ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {list(_ROLES)}")
    if condition not in config.evaluation.conditions:
        raise ValueError(
            f"condition {condition!r} not in config conditions {config.evaluation.conditions}"
        )

    base = config.solver if role == "solver" else config.verifier
    role_config = base
    if model is not None:
        role_config = replace(role_config, model=model)
    if system_prompt is not None:
        role_config = replace(role_config, system_prompt=system_prompt)

    granted = config.tools.solver if role == "solver" else config.tools.verifier
    if tools is not None:
        granted = tuple(tools)
    # A role has tools when the tool condition is active and it was granted any tool:
    # the internal ``python_code`` tag path, a public tool the model calls as a
    # structured tool_call, or both (#162).
    feedback_mode = feedback_mode_for_condition(condition)
    has_tools = condition in FEEDBACK_CONDITIONS and bool(granted)
    schemas = _tool_schemas_for(granted, has_tools)
    tool_ids = runtime_tools_for(granted) if has_tools else ()

    backend = backend or _backend_for(
        role_config, _DEFAULT_FAKE_SOLVER if role == "solver" else _DEFAULT_FAKE_VERIFIER
    )
    if role == "solver":
        resolved_prompt = role_config.system_prompt or (
            _SOLVER_TOOL if has_tools else _SOLVER_NOTOOL
        )
    else:
        resolved_prompt = role_config.system_prompt or (
            _VERIFIER_TOOL if has_tools else _VERIFIER_NOTOOL
        )

    runtime = _runtime(
        backend,
        role_config,
        session_id=session_id,
        actor=role,
        branch_id=branch_id,
        store=store,
        has_tools=has_tools,
        max_tool_calls=config.tools.max_tool_calls,
        timeout_s=config.tools.timeout_s,
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
        backend_is_fake=role_config.backend == "fake",
        seed=seed,
        tool_schemas=schemas,
        allowed_tool_ids=tool_ids,
        feedback_mode=feedback_mode,
        event_producer="reasoning.agent_graph",
    )
    return RoleRuntime(
        runtime=runtime,
        system_prompt=resolved_prompt,
        has_tools=has_tools,
        env_records_tools=_uses_store_sink(
            has_tools, role_config.backend == "fake", tool_bridge_factory
        ),
    )


def build_vanilla_workflow(
    config: WorkflowConfig,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend: GenerationBackend | None = None,
    verifier_backend: GenerationBackend | None = None,
    lean4_runner: Lean4Runner | None = None,
    lean4_source_builder: Lean4SourceBuilder | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
    branch_id: str = "main",
) -> VanillaWorkflow:
    """Assemble a runnable VanillaWorkflow for one problem run.

    The Python-tool path is composed against the **production** Environment
    stack: ``ToolGateway -> GatewayToolBridge -> AgentEnvironment ->
    AgentRuntimeEnvironmentAdapter``, with Environment tool captures written to the
    same ``store``. A ``tool_bridge_factory`` may be injected (a ``FakeToolBridge``
    for hermetic tests, or a pre-composed real bridge); a real backend with no
    injection builds a real ``GatewayToolBridge``. Only the offline ``fake`` backend
    with no injection falls back to the self-contained reference
    ``PythonToolEnvironment`` so CI needs no sandbox. ``condition`` must be one the
    config's evaluation block allows.
    """

    if condition not in config.evaluation.conditions:
        raise ValueError(
            f"condition {condition!r} not in config conditions {config.evaluation.conditions}"
        )

    feedback_mode = feedback_mode_for_condition(condition)
    tool_condition = condition != "no_tool"

    # A role has tools when a tool condition is active and it was granted either
    # the internal ``python_code`` tag path, a public structured-call tool, or both.
    # Lean4 itself never receives model tools, so verifier grants are effective only
    # for the LLM judge.
    solver_has_tools = tool_condition and bool(config.tools.solver)
    verifier_has_tools = (
        config.verifier.kind == "llm_as_judge" and tool_condition and bool(config.tools.verifier)
    )
    solver_schemas = _tool_schemas_for(config.tools.solver, solver_has_tools)
    verifier_schemas = _tool_schemas_for(config.tools.verifier, verifier_has_tools)
    solver_tool_ids = config.tools.runtime_tools("solver") if solver_has_tools else ()
    verifier_tool_ids = config.tools.runtime_tools("verifier") if verifier_has_tools else ()

    solver_role = config.solver
    if config.verifier.kind == "lean4" and config.verifier.lean4.solver_max_tokens is not None:
        solver_role = replace(
            config.solver,
            max_tokens=config.verifier.lean4.solver_max_tokens,
        )

    solver_backend = solver_backend or _backend_for(solver_role, _DEFAULT_FAKE_SOLVER)

    solver_runtime = _runtime(
        solver_backend,
        solver_role,
        session_id=session_id,
        actor="solver",
        branch_id=branch_id,
        store=store,
        has_tools=solver_has_tools,
        max_tool_calls=config.tools.max_tool_calls,
        timeout_s=config.tools.timeout_s,
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
        backend_is_fake=solver_role.backend == "fake",
        seed=seed,
        tool_schemas=solver_schemas,
        allowed_tool_ids=solver_tool_ids,
        feedback_mode=feedback_mode,
    )
    verifier_runtime: AgentRuntime | None = None
    configured_verifier: Lean4Verifier | None = None
    if config.verifier.kind == "llm_as_judge":
        if lean4_runner is not None or lean4_source_builder is not None:
            raise ValueError("Lean4 injections require verifier.kind='lean4'")
        verifier_backend = verifier_backend or _backend_for(config.verifier, _DEFAULT_FAKE_VERIFIER)
        verifier_runtime = _runtime(
            verifier_backend,
            config.verifier,
            session_id=session_id,
            actor="verifier",
            branch_id=branch_id,
            store=store,
            has_tools=verifier_has_tools,
            max_tool_calls=config.tools.max_tool_calls,
            timeout_s=config.tools.timeout_s,
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            backend_is_fake=config.verifier.backend == "fake",
            seed=seed,
            tool_schemas=verifier_schemas,
            allowed_tool_ids=verifier_tool_ids,
            feedback_mode=feedback_mode,
        )
    else:
        if verifier_backend is not None:
            raise ValueError("verifier_backend is only valid for llm_as_judge")
        lean4 = config.verifier.lean4
        runner = lean4_runner or SandboxLean4Runner(
            image=lean4.image,
            command=lean4.command,
            workdir=lean4.workdir,
            timeout_s=lean4.timeout_s,
        )
        source_builder = lean4_source_builder or TemplateLean4SourceBuilder(
            placeholder=lean4.proof_placeholder
        )
        configured_verifier = Lean4Verifier(
            runner,
            store=store,
            source_builder=source_builder,
        )

    solver_base = _SOLVER_BASE
    if config.verifier.kind == "lean4":
        solver_base = (
            f"{_LEAN4_SOLVER_BASE} The placeholder is {config.verifier.lean4.proof_placeholder!r}."
        )
    solver_system = config.solver.system_prompt or (
        solver_base + _SOLVER_TOOL_SUFFIX if solver_has_tools else solver_base
    )
    verifier_system = None
    if config.verifier.kind == "llm_as_judge":
        verifier_system = config.verifier.system_prompt or (
            _VERIFIER_TOOL if verifier_has_tools else _VERIFIER_NOTOOL
        )
    # The production Environment writes tool events to the store via its sink; the
    # offline reference Environments do not. Tell the workflow which, so exactly one
    # layer emits each tool round-trip (no duplicate TOOL_CALLED).
    #
    # Resolved PER ROLE. The two roles can land on different Environments -- a fake
    # solver runs the offline reference Environment while a real verifier runs the
    # production stack -- and a single combined flag would let the verifier's sink
    # suppress the solver's only writer. That used to cost only trajectory detail;
    # now that traj.jsonl is the authoritative cost ledger it would publish an
    # under-count stamped as complete evidence.
    solver_env_records_tools = _uses_store_sink(
        solver_has_tools, config.solver.backend == "fake", tool_bridge_factory
    )
    verifier_env_records_tools = config.verifier.kind == "llm_as_judge" and _uses_store_sink(
        verifier_has_tools, config.verifier.backend == "fake", tool_bridge_factory
    )
    snapshot = _config_snapshot(
        config,
        condition,
        solver_system,
        verifier_system,
        solver_role=solver_role,
        feedback_mode=feedback_mode,
    )

    return VanillaWorkflow(
        solver_runtime=solver_runtime,
        verifier_runtime=verifier_runtime,
        verifier=configured_verifier,
        trajectory=store,
        session_id=session_id,
        condition=condition,
        config_digest=config_digest(config),
        solver_system=solver_system,
        verifier_system=verifier_system,
        verifier_kind=config.verifier.kind,
        branch_id=branch_id,
        max_rounds=config.max_rounds,
        config_snapshot=snapshot,
        solver_env_records_tools=solver_env_records_tools,
        verifier_env_records_tools=verifier_env_records_tools,
    )


def _tool_schemas_for(
    granted: tuple[str, ...],
    has_tools: bool,
) -> tuple[dict[str, object], ...]:
    """Return the OpenAI schemas this role may see, in catalog order.

    Empty unless the tool condition is active and the role was granted a public
    tool. ``python_code`` is deliberately excluded: it is the internal v2 tag
    path, is not model-visible, and advertising it as a function would give the
    model two ways to ask for the same thing.

    The schema list is the tool advertisement; the role prompt is left as #158
    wrote it so the matched-condition wording stays comparable.
    """
    if not has_tools:
        return ()
    return tuple(get_tool_spec(tool_id).to_openai_tool() for tool_id in public_tools_for(granted))


def _uses_store_sink(
    role_has_tools: bool,
    backend_is_fake: bool,
    tool_bridge_factory: ToolBridgeFactory | None,
) -> bool:
    """Whether this role's Environment writes tool events to the trajectory store.

    Mirrors :func:`_runtime`'s env selection: only the production AgentEnvironment
    (injected bridge, or a real backend) carries a store sink; the offline reference
    ``PythonToolEnvironment`` / ``TextEnvironment`` do not.
    """

    if not role_has_tools:
        return False
    if tool_bridge_factory is not None:
        return True
    return not backend_is_fake


def _config_snapshot(
    config: WorkflowConfig,
    condition: str,
    solver_system: str,
    verifier_system: str | None,
    *,
    solver_role: RoleConfig,
    feedback_mode: str,
) -> dict:
    """A redacted, full config snapshot for the trajectory (#158): resolved prompts,
    decoding, tool grants, rounds, dataset, seeds -- but never api_key / base_url."""

    def role(cfg, system: str) -> dict:
        return {
            "backend": cfg.backend,
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "max_turns": cfg.max_turns,
            "system_prompt": system,
        }

    # The workflow mode is the one structural decision code makes on the run's
    # behalf, so a branch's snapshot must say which topology produced it -- otherwise
    # an ensemble branch and a plain single run are indistinguishable in the
    # trajectory except by branch_id convention. Mode-specific knobs ride along only
    # when they apply, which keeps a single-preset snapshot byte-identical to
    # pre-#160 runs.
    plan_mode_snapshot: dict[str, Any] = {}
    if not (config.workflow.mode == "preset" and config.workflow.preset == "single"):
        plan_mode_snapshot["workflow"] = {
            "mode": config.workflow.mode,
            "preset": config.workflow.preset if config.workflow.mode == "preset" else None,
        }

    verifier_snapshot: dict[str, object]
    if config.verifier.kind == "llm_as_judge":
        assert verifier_system is not None
        verifier_snapshot = {
            "kind": config.verifier.kind,
            **role(config.verifier, verifier_system),
        }
    else:
        lean4 = config.verifier.lean4
        verifier_snapshot = {
            "kind": config.verifier.kind,
            "lean4": {
                "image": lean4.image,
                "command": list(lean4.command),
                "workdir": lean4.workdir,
                "timeout_s": lean4.timeout_s,
                "proof_placeholder": lean4.proof_placeholder,
                "solver_max_tokens": lean4.solver_max_tokens,
            },
        }

    return {
        "kind": config.kind,
        "condition": condition,
        "feedback_mode": feedback_mode,
        "max_rounds": config.max_rounds,
        **plan_mode_snapshot,
        "solver": role(solver_role, solver_system),
        "verifier": verifier_snapshot,
        "tools": {
            "solver": list(config.tools.solver),
            "verifier": list(config.tools.verifier),
            "max_tool_calls": config.tools.max_tool_calls,
            "timeout_s": config.tools.timeout_s,
        },
        "evaluation": {
            "dataset": config.evaluation.dataset,
            "seed_base": config.evaluation.seed_base,
            "k": config.evaluation.k,
        },
    }


def backend_for_role(role: RoleConfig) -> GenerationBackend:
    """Build a real (``openai_compatible``) backend for a role.

    Public so the batch runner can build each real backend once and share it across
    cells (a fresh client per cell would open thousands of httpx connections over the
    1,920-run matrix). Fake backends are NOT built here: ``ScriptedBackend`` is
    stateful and must stay per-cell, so ``build_vanilla_workflow`` handles those.
    """

    if role.backend != "openai_compatible":
        raise ValueError(
            f"backend_for_role expects an openai_compatible role, got {role.backend!r}"
        )
    if not (role.base_url or "").strip():  # defense in depth; RoleConfig also validates
        raise ValueError("openai_compatible backend requires base_url")
    return OpenAICompatibleBackend(
        base_url=role.base_url,
        api_key=role.api_key or "EMPTY",
        timeout=role.request_timeout_s,
    )


def _backend_for(role: RoleConfig, fake_text: str) -> GenerationBackend:
    if role.backend == "fake":
        return ScriptedBackend(fake_text)
    if role.backend == "openai_compatible":
        return backend_for_role(role)
    raise ValueError(f"unsupported backend {role.backend!r}")  # pragma: no cover


def _runtime(
    backend: GenerationBackend,
    role: RoleConfig,
    *,
    session_id: str,
    actor: str,
    branch_id: str,
    store: TrajectoryStore,
    has_tools: bool,
    max_tool_calls: int,
    timeout_s: float,
    tool_executor_factory: ToolExecutorFactory | None,
    tool_bridge_factory: ToolBridgeFactory | None,
    backend_is_fake: bool,
    seed: int | None,
    tool_schemas: tuple[dict[str, object], ...] = (),
    allowed_tool_ids: tuple[str, ...] = (),
    feedback_mode: str = "differentiated",
    event_producer: str = "reasoning.vanilla_workflow",
) -> AgentRuntime:
    env_records_tools = _uses_store_sink(has_tools, backend_is_fake, tool_bridge_factory)

    def persist_partial_result(task: AgentTask, result: AgentResult) -> None:
        raw_round = task.metadata.get("round", 0)
        round_index = (
            raw_round
            if isinstance(raw_round, int) and not isinstance(raw_round, bool) and raw_round >= 0
            else 0
        )
        emit_model_turns(
            store,
            session_id,
            branch_id,
            actor,
            result,
            round_index,
            producer=event_producer,
        )
        if not env_records_tools:
            emit_tool_events(
                store,
                session_id,
                branch_id,
                actor,
                result,
                round_index,
                producer=event_producer,
            )

    if not has_tools:

        def env_factory(round_index: int = 0):  # no tools: round is irrelevant
            return TextEnvironment()
    elif tool_bridge_factory is not None:
        # Injected bridge (a FakeToolBridge for hermetic tests, or a pre-composed
        # real bridge): drive it through the production AgentEnvironment + adapter.
        def env_factory(round_index: int = 0):
            return _production_env(
                tool_bridge_factory(),
                store=store,
                session_id=session_id,
                actor=actor,
                branch_id=branch_id,
                timeout_s=timeout_s,
                round_index=round_index,
                feedback_mode=feedback_mode,
            )
    elif backend_is_fake:
        # Offline CI only: the self-contained reference Environment executes real
        # <python_code> parsing against a fake (or injected) executor with no sandbox.
        executor_factory = tool_executor_factory or FakeToolExecutor

        def env_factory(round_index: int = 0):
            context = ExecutionContext(session_id=session_id, actor=actor, timeout_s=timeout_s)
            return PythonToolEnvironment(
                executor_factory(),
                context,
                max_tool_calls=max_tool_calls,
                allowed_tool_ids=allowed_tool_ids,
                feedback_mode=feedback_mode,
            )
    else:
        # Real backend: the production Tool stack through an isolated sandbox.
        def env_factory(round_index: int = 0):
            gateway = ToolGateway(runtime=ExecutionRuntime())
            bridge = GatewayToolBridge(
                gateway,
                max_tool_calls=max_tool_calls,
                allowed_tool_ids=allowed_tool_ids,
            )
            return _production_env(
                bridge,
                store=store,
                session_id=session_id,
                actor=actor,
                branch_id=branch_id,
                timeout_s=timeout_s,
                round_index=round_index,
                feedback_mode=feedback_mode,
            )

    return AlphaApolloAgentRuntime(
        backend,
        model=role.model,
        env_factory=env_factory,
        temperature=role.temperature,
        max_tokens=role.max_tokens,
        max_turns=role.max_turns if has_tools else 1,
        seed=seed,
        tools=tool_schemas,
        partial_result_observer=persist_partial_result,
    )


def _production_env(
    bridge: ToolBridge,
    *,
    store: TrajectoryStore,
    session_id: str,
    actor: str,
    branch_id: str,
    timeout_s: float,
    round_index: int = 0,
    feedback_mode: str = "differentiated",
) -> AgentRuntimeEnvironmentAdapter:
    # Environment owns tag parsing and episode state; it writes its granular tool
    # captures to the same run trajectory store. The adapter binds resolved identity
    # to the runtime's positional init(system, prompt) and fails loud if the episode
    # ends on a tool turn, so a tool call can never be scored as a final answer.
    # round_index is propagated so a Solver revision / later Verifier round is recorded
    # under its real round, not the adapter's default 0.
    env = AgentEnvironment(
        tool_bridge=bridge,
        event_sink=TrajectoryEnvironmentEventSink(store),
        execution_mode="isolated",
        tool_timeout_s=timeout_s,
        feedback_mode=feedback_mode,
    )
    return AgentRuntimeEnvironmentAdapter(
        env,
        session_id=session_id,
        actor=actor,
        branch_id=branch_id,
        round_index=round_index,
        episode_context={"actor": actor},
    )
