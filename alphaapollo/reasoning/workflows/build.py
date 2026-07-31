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
policy-only and object-injected. The ``no_tool`` / ``python_code`` distinction is
realized here purely from config: a role gets a tool Environment only when the
condition is ``python_code`` *and* that role lists ``python_code`` in its tool
permissions; otherwise it gets a minimal text Environment.
"""

from __future__ import annotations

from collections.abc import Callable

from alphaapollo.common.execution.protocols import ExecutionContext, ToolExecutor
from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.runtimes.agent_runtime import AgentRuntime
from alphaapollo.reasoning.runtimes.alphaapollo_runtime import AlphaApolloAgentRuntime
from alphaapollo.reasoning.runtimes.environments import PythonToolEnvironment, TextEnvironment
from alphaapollo.reasoning.workflows.config import RoleConfig, WorkflowConfig, config_digest
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor, ScriptedBackend
from alphaapollo.reasoning.workflows.vanilla import VanillaWorkflow

__all__ = ["ToolExecutorFactory", "build_vanilla_workflow"]

# A factory so Solver and Verifier get independent executor state when needed.
ToolExecutorFactory = Callable[[], ToolExecutor]

_SOLVER_NOTOOL = (
    "You are a careful mathematician. Solve the problem step by step and put the "
    "final answer in \\boxed{...}. Only the boxed value is graded."
)
_SOLVER_TOOL = (
    "You are a careful mathematician. Solve the problem step by step. You may run "
    "Python by emitting a <python_code>...</python_code> block; its result returns as "
    "<tool_response>...</tool_response> and you continue. When done, put the final "
    "answer in \\boxed{...}. Only the boxed value is graded."
)
_VERIFIER_NOTOOL = (
    "You are a rigorous verifier. Check whether the candidate solution's final answer "
    "is correct and its reasoning is sound. Do not solve from scratch unless needed to "
    "check. End your reply with a line 'VERDICT: PASS' or 'VERDICT: FAIL'. On FAIL, add "
    "one 'FEEDBACK: <specific issue>' line."
)
_VERIFIER_TOOL = (
    "You are a rigorous verifier. Check whether the candidate solution's final answer "
    "is correct and its reasoning is sound. You may run Python by emitting a "
    "<python_code>...</python_code> block; its result returns as <tool_response>. End "
    "your reply with a line 'VERDICT: PASS' or 'VERDICT: FAIL'. On FAIL, add one "
    "'FEEDBACK: <specific issue>' line."
)

_DEFAULT_FAKE_SOLVER = "Working through it.\n\\boxed{0}"
_DEFAULT_FAKE_VERIFIER = "Checked the solution.\nVERDICT: PASS"


def build_vanilla_workflow(
    config: WorkflowConfig,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend: GenerationBackend | None = None,
    verifier_backend: GenerationBackend | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    branch_id: str = "main",
) -> VanillaWorkflow:
    """Assemble a runnable VanillaWorkflow for one problem run.

    Backends and the tool executor may be injected (tests, real vLLM); otherwise
    they are built from the config -- ``fake`` yields deterministic offline
    backends and a fake tool executor. ``condition`` must be one the config's
    evaluation block allows.
    """

    if condition not in config.evaluation.conditions:
        raise ValueError(
            f"condition {condition!r} not in config conditions {config.evaluation.conditions}"
        )

    solver_has_tools = condition == "python_code" and "python_code" in config.tools.solver
    verifier_has_tools = condition == "python_code" and "python_code" in config.tools.verifier

    solver_backend = solver_backend or _backend_for(config.solver, _DEFAULT_FAKE_SOLVER)
    verifier_backend = verifier_backend or _backend_for(config.verifier, _DEFAULT_FAKE_VERIFIER)

    solver_runtime = _runtime(
        solver_backend,
        config.solver,
        session_id=session_id,
        actor="solver",
        has_tools=solver_has_tools,
        max_tool_calls=config.tools.max_tool_calls,
        timeout_s=config.tools.timeout_s,
        tool_executor_factory=tool_executor_factory,
        backend_is_fake=config.solver.backend == "fake",
        seed=seed,
    )
    verifier_runtime = _runtime(
        verifier_backend,
        config.verifier,
        session_id=session_id,
        actor="verifier",
        has_tools=verifier_has_tools,
        max_tool_calls=config.tools.max_tool_calls,
        timeout_s=config.tools.timeout_s,
        tool_executor_factory=tool_executor_factory,
        backend_is_fake=config.verifier.backend == "fake",
        seed=seed,
    )

    return VanillaWorkflow(
        solver_runtime=solver_runtime,
        verifier_runtime=verifier_runtime,
        trajectory=store,
        session_id=session_id,
        condition=condition,
        config_digest=config_digest(config),
        solver_system=config.solver.system_prompt
        or (_SOLVER_TOOL if solver_has_tools else _SOLVER_NOTOOL),
        verifier_system=config.verifier.system_prompt
        or (_VERIFIER_TOOL if verifier_has_tools else _VERIFIER_NOTOOL),
        branch_id=branch_id,
        max_rounds=config.max_rounds,
    )


def _backend_for(role: RoleConfig, fake_text: str) -> GenerationBackend:
    if role.backend == "fake":
        return ScriptedBackend(fake_text)
    if role.backend == "openai_compatible":
        assert role.base_url is not None  # enforced by RoleConfig validation
        return OpenAICompatibleBackend(base_url=role.base_url, api_key=role.api_key or "EMPTY")
    raise ValueError(f"unsupported backend {role.backend!r}")  # pragma: no cover


def _runtime(
    backend: GenerationBackend,
    role: RoleConfig,
    *,
    session_id: str,
    actor: str,
    has_tools: bool,
    max_tool_calls: int,
    timeout_s: float,
    tool_executor_factory: ToolExecutorFactory | None,
    backend_is_fake: bool,
    seed: int | None,
) -> AgentRuntime:
    if has_tools:
        factory = tool_executor_factory
        if factory is None:
            if not backend_is_fake:
                raise ValueError(
                    "python_code condition requires a tool_executor_factory for a real backend"
                )
            factory = FakeToolExecutor

        def env_factory():
            # timeout_s is a system-owned hard bound so a model-written infinite loop
            # cannot pin a worker forever; a conforming executor must fail closed.
            context = ExecutionContext(session_id=session_id, actor=actor, timeout_s=timeout_s)
            return PythonToolEnvironment(factory(), context, max_tool_calls=max_tool_calls)
    else:

        def env_factory():
            return TextEnvironment()

    return AlphaApolloAgentRuntime(
        backend,
        model=role.model,
        env_factory=env_factory,
        temperature=role.temperature,
        max_tokens=role.max_tokens,
        max_turns=role.max_turns if has_tools else 1,
        seed=seed,
    )
