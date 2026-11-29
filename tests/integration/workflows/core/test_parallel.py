"""Event-gated DAG contracts using actual Core dispatch and Native runtimes."""

import concurrent.futures
import copy
import json
import threading
import time
from contextlib import contextmanager

import pytest
from alphacore.execution.concurrency import ResourceLimits, ResourceOwner, Settlement
from alphacore.generation import (
    BackendCapabilities,
    GenerationBackend,
    GenerationDispatchCapabilities,
    GenerationDispatcher,
    GenerationResponse,
)

from alphaapollo.native_runtime import AlphaApolloAgentRuntime, NativeSchedulingOptions
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.tool_execution.control import RunControl
from alphaapollo.tool_execution.environments.base import (
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.workflows.config import ConfigError, parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.generation_binding import WorkflowGenerationBinding
from alphaapollo.workflows.plans import WorkflowPlan

NAMES = ("research", "code", "analysis", "synthesis")


def mapping(limit=3):
    return {
        "version": 1,
        "name": "parallel_roles",
        "roles": [{"id": name, "target": name, "system_prompt": name} for name in NAMES],
        "steps": [
            {"id": name, "kind": "agent", "role": name, "output": name == "synthesis"}
            for name in NAMES
        ],
        "parallel": {
            "max_parallel_roles": limit,
            "inputs": {
                "research": {},
                "code": {},
                "analysis": {},
                "synthesis": {name: name for name in NAMES[:-1]},
            },
        },
    }


def until(predicate):
    end = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.002)


@contextmanager
def rig(
    *,
    limit=3,
    role_limit=3,
    role_pending=16,
    generation_limit=4,
    shared=False,
    observer=None,
    remote=False,
    result_reason="model_output",
    result_success=None,
    workflow_mapping=None,
    cancel_error=None,
):
    control = RunControl()
    owner = ResourceOwner(
        {
            "roles": ResourceLimits(role_limit, role_pending),
            "generation": ResourceLimits(generation_limit, 32),
        }
    )
    starts = {name: threading.Event() for name in NAMES}
    gates, failures, requests, contexts = {}, {}, [], []
    dispatchers, runtimes = [], {}

    class Model(GenerationBackend):
        def __init__(self, name):
            self.name = name

        @property
        def capabilities(self):
            return BackendCapabilities(False, False, True, "local_engine")

        @property
        def dispatch_capabilities(self):
            return GenerationDispatchCapabilities("thread", 1, remote=remote)

        def _generate_batch(self, items):
            output = []
            for request in items:
                requests.append((self.name, request))
                starts[self.name].set()
                if self.name in gates:
                    assert gates[self.name].wait(8)
                if self.name in failures:
                    raise failures[self.name]
                output.append(
                    GenerationResponse(
                        request.request_id,
                        self.name + " answer",
                        request.group_id,
                        request.sample_id,
                    )
                )
            return output

    class Environment:
        def init(self, context):
            self.thread = threading.get_ident()
            contexts.append(context)
            return EnvironmentInitResult(context.user_prompt)

        def project_response(self, response):
            assert threading.get_ident() == self.thread
            return response

        def step(self, response):
            return EnvironmentTransition(
                response.content,
                0,
                True,
                success=result_success,
                termination_reason=result_reason,
            )

        def continuation_messages(self, response, transition):
            return ()

        def terminate(self, reason):
            assert threading.get_ident() == self.thread

        def close(self):
            assert threading.get_ident() == self.thread

    for name in NAMES:
        dispatcher = GenerationDispatcher(Model(name), owner=owner, resource="generation")
        dispatchers.append(dispatcher)
        runtimes[name] = AlphaApolloAgentRuntime(
            dispatcher.backend,
            model="model",
            generation_dispatcher=dispatcher,
            scheduling=NativeSchedulingOptions("independent", 1, 0.05),
            environment_factory=lambda task: Environment(),
            execution_control=control,
        )
    if shared:
        runtimes["code"] = runtimes["research"]
    if cancel_error is not None:

        def fail_stop(reason):
            raise cancel_error

        runtimes["research"].terminate = fail_stop
    binding = WorkflowGenerationBinding(
        owner,
        {name: "generation" for name in NAMES},
        {name: NativeSchedulingOptions("independent", 1) for name in NAMES},
        role_resource="roles",
    )
    executor = WorkflowExecutor(
        WorkflowPlan(parse_workflow_config(workflow_mapping or mapping(limit))),
        runtimes,
        {},
        role_binding=binding,
        execution_control=control,
        step_observer=observer,
    )
    try:
        yield executor, starts, gates, failures, requests, contexts, owner, control
    finally:
        for gate in gates.values():
            gate.set()
        if remote:
            # Unknown appears only after this constructed provider's local call ended.
            for snapshot in owner.snapshot():
                for operation_id in snapshot.unknown_operation_ids:
                    owner.reconcile(
                        Settlement(operation_id, "failed", "constructed provider confirmed stop")
                    )
        report = executor.close(5)
        if cancel_error is None:
            assert report is None or report.closed
        else:
            assert report.cleanup_errors and not report.unresolved_operation_ids
        for runtime in set(runtimes.values()):
            runtime.close(5)
        for dispatcher in dispatchers:
            assert dispatcher.close(5).closed
        assert owner.close(5).closed


def test_three_roles_start_then_join_once_with_named_inputs_and_isolated_sessions():
    with rig() as (executor, starts, gates, _, requests, contexts, _, _):
        gates.update({name: threading.Event() for name in NAMES[:-1]})
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("input", "task"))
            try:
                assert all(starts[name].wait(4) for name in NAMES[:-1])
                assert not starts["synthesis"].is_set()
                for name in reversed(NAMES[:-1]):
                    gates[name].set()
                result = future.result(5)
            finally:
                for event in gates.values():
                    event.set()
        assert result.status == "completed"
        assert [step.step_id for step in result.steps] == list(NAMES)
        assert len([name for name, _ in requests if name == "synthesis"]) == 1
        joined = next(
            context
            for context in contexts
            if context.actor == "solver" and context.metadata["workflow_step_id"] == "synthesis"
        )
        assert set(joined.metadata["workflow_join_inputs"]) == set(NAMES[:-1])
        assert all(name + " answer" in joined.user_prompt for name in NAMES[:-1])
        assert len({context.session_id for context in contexts}) == 4
        assert len({context.branch_id for context in contexts}) == 4
        from alphaapollo.records.workflow.storage import workflow_result_record

        durable = json.loads(json.dumps(workflow_result_record(result)))
        assert len(durable["steps"]) == 4


def test_ready_successor_advances_while_an_unrelated_branch_remains_blocked():
    raw = mapping()
    raw["parallel"]["inputs"]["analysis"] = {"code": "code"}
    with rig(workflow_mapping=raw) as (executor, starts, gates, _, _, _, _, _):
        gates["research"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("i", "task"))
            try:
                assert starts["research"].wait(4)
                assert starts["analysis"].wait(4)
                assert not gates["research"].is_set() and not starts["synthesis"].is_set()
            finally:
                gates["research"].set()
            assert future.result(5).status == "completed"


@pytest.mark.parametrize("local,shared_limit", [(1, 3), (3, 1)])
def test_role_limits_apply_before_generation(local, shared_limit):
    with rig(limit=local, role_limit=shared_limit) as (executor, starts, gates, _, _, _, _, _):
        gates["research"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("i", "task"))
            try:
                assert starts["research"].wait(4)
                assert not starts["code"].is_set() and not starts["analysis"].is_set()
            finally:
                gates["research"].set()
            assert future.result(5).status == "completed"


def test_required_failure_cancels_siblings_without_freeing_running_role_permits():
    failure = RuntimeError("constructed failure")
    with rig() as (executor, starts, gates, failures, _, _, owner, _):
        gates.update({name: threading.Event() for name in ("research", "code")})
        failures["code"] = failure
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("i", "task"))
            try:
                assert starts["research"].wait(4) and starts["code"].wait(4)
                gates["code"].set()
                with pytest.raises(RuntimeError):
                    future.result(4)
                assert not starts["synthesis"].is_set()
                assert not executor.parallel_cleanup_report.closed
                assert next(
                    s for s in owner.snapshot() if s.resource == "roles"
                ).running_operation_ids
                with pytest.raises(RuntimeError, match="unresolved"):
                    executor.run(WorkflowInput("new", "task"))
            finally:
                gates["research"].set()


def test_observer_failure_never_triggers_synthesis_or_observer_retry():
    calls = []

    def observe(record):
        calls.append(record.step_id)
        if len(calls) == 1:
            raise OSError("journal failed")

    with rig(observer=observe) as (executor, starts, _, _, _, _, _, _):
        with pytest.raises(OSError, match="journal failed"):
            executor.run(WorkflowInput("i", "task"))
        until(lambda: executor.parallel_cleanup_report.closed)
        assert not starts["synthesis"].is_set()
        assert len(calls) == len(set(calls))
        assert executor.parallel_step_results


def test_run_control_cancellation_retains_roles_until_model_work_really_ends():
    with rig() as (executor, starts, gates, _, _, _, _, control):
        gates.update({name: threading.Event() for name in NAMES[:-1]})
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("i", "task"))
            try:
                assert all(starts[name].wait(4) for name in NAMES[:-1])
                control.cancel()
                with pytest.raises(RuntimeError):
                    future.result(3)
                assert not executor.close(0).closed
                assert not starts["synthesis"].is_set()
            finally:
                for gate in gates.values():
                    gate.set()


def test_unknown_generation_holds_role_until_explicit_provider_settlement():
    with rig(remote=True) as (executor, _, _, failures, _, _, owner, _):
        failures["research"] = RuntimeError("constructed remote failure")
        with pytest.raises(RuntimeError):
            executor.run(WorkflowInput("i", "task"))
        until(lambda: any(s.unknown_operation_ids for s in owner.snapshot()))
        assert not executor.parallel_cleanup_report.closed
        for snapshot in owner.snapshot():
            for operation_id in snapshot.unknown_operation_ids:
                owner.reconcile(
                    Settlement(operation_id, "failed", "constructed provider confirmed stop")
                )
        until(lambda: executor.parallel_cleanup_report.closed)


def test_cancel_callback_error_remains_visible_after_work_physically_ends():
    fault = RuntimeError("constructed stop callback failure")
    with rig(cancel_error=fault) as (executor, starts, gates, _, _, _, _, control):
        gates.update({name: threading.Event() for name in NAMES[:-1]})
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(executor.run, WorkflowInput("i", "task"))
            try:
                assert all(starts[name].wait(4) for name in NAMES[:-1])
                control.cancel()
                with pytest.raises(RuntimeError):
                    future.result(3)
            finally:
                for gate in gates.values():
                    gate.set()
        until(lambda: executor._parallel_session.finished.is_set())
        report = executor.parallel_cleanup_report
        assert not report.closed and not report.unresolved_operation_ids
        assert any(item.error is fault for item in report.cleanup_errors)


def test_stop_during_final_checkpoint_does_not_return_success():
    holder = {}

    def observe(record):
        if record.step_id == "synthesis":
            holder["control"].cancel()

    with rig(observer=observe) as (executor, _, _, _, _, _, _, control):
        holder["control"] = control
        with pytest.raises(RuntimeError):
            executor.run(WorkflowInput("i", "task"))
        assert len(executor.parallel_step_results) == 4


@pytest.mark.parametrize(
    "problem", ["cycle", "unknown", "unused", "entry", "transitions", "template", "empty_template"]
)
def test_invalid_dag_fails_during_config_validation(problem):
    raw = mapping()
    if problem == "cycle":
        raw["parallel"]["inputs"]["research"] = {"loop": "synthesis"}
    if problem == "unknown":
        raw["parallel"]["inputs"]["synthesis"]["bad"] = "absent"
    if problem == "unused":
        del raw["parallel"]["inputs"]["synthesis"]["analysis"]
    if problem == "entry":
        raw["entry_step"] = "research"
    if problem == "transitions":
        raw["transitions"] = [{"source": "research", "target": "code"}]
    if problem == "template":
        raw["steps"][-1]["input_template"] = "{problem}"
    if problem == "empty_template":
        raw["steps"][-1]["input_template"] = ""
    with pytest.raises(ConfigError):
        parse_workflow_config(raw)


def test_dag_inputs_are_immutable_and_configuration_is_not_aliased():
    raw = mapping()
    config = parse_workflow_config(raw)
    raw["parallel"]["inputs"]["synthesis"].clear()
    assert len(config.parallel.inputs["synthesis"]) == 3
    with pytest.raises(TypeError):
        config.parallel.inputs["synthesis"]["x"] = "code"


def test_input_mapping_order_does_not_change_join_prompt_or_candidate_selection():
    prompts = []
    for reverse in (False, True):
        raw = mapping()
        raw["steps"][-1]["input_template"] = "{inputs}\n{previous_output}\n{candidate}"
        if reverse:
            raw["parallel"]["inputs"]["synthesis"] = dict(
                reversed(list(raw["parallel"]["inputs"]["synthesis"].items()))
            )
        with rig(workflow_mapping=raw) as (executor, _, _, _, _, contexts, _, _):
            executor.run(WorkflowInput("i", "task"))
            prompts.append(
                next(
                    c.user_prompt for c in contexts if c.metadata["workflow_step_id"] == "synthesis"
                )
            )
    assert prompts[0] == prompts[1]


def test_shared_runtime_is_serialized_and_input_identity_is_preserved():
    with rig(shared=True) as (executor, _, _, _, requests, contexts, _, _):
        result = executor.run_batch([WorkflowInput("a", "first"), WorkflowInput("b", "second")])
        assert [item.input_id for item in result] == ["a", "b"]
        assert all(len(item.steps) == 4 for item in result)
        assert len(contexts) == len({context.session_id for context in contexts}) == 8
        assert len([name for name, _ in requests if name == "research"]) == 4


def test_budget_exhaustion_is_not_a_successful_required_branch():
    with rig(result_reason="max_turns") as (executor, starts, _, _, _, _, _, _):
        with pytest.raises(RuntimeError, match="did not complete"):
            executor.run(WorkflowInput("i", "task"))
        assert not starts["synthesis"].is_set()


def test_saturated_role_queue_waits_for_capacity_and_finishes_all_roots():
    # One running permit and one pending slot against three ready roots: the
    # third submission hits AdmissionQueueFull and must wait, not abort.
    with rig(role_limit=1, role_pending=1) as (
        executor,
        starts,
        _,
        _,
        requests,
        _,
        _,
        control,
    ):
        result = executor.run(WorkflowInput("i", "task"))
        assert result.status == "completed"
        assert [step.step_id for step in result.steps] == list(NAMES)
        assert len([name for name, _ in requests if name == "synthesis"]) == 1
        assert not control.cancelled


def test_domain_success_reaches_synthesis_without_native_reasons():
    # Circle Packing terminates with its own reason and carries the verdict on
    # the transition; the join must accept that completion evidence.
    with rig(result_reason="success", result_success=True) as (
        executor,
        _,
        _,
        _,
        requests,
        _,
        _,
        _,
    ):
        result = executor.run(WorkflowInput("i", "task"))
        assert result.status == "completed"
        assert len([name for name, _ in requests if name == "synthesis"]) == 1


@pytest.mark.parametrize("reason", ["invalid_packing", "completed", "final", "model_output"])
def test_domain_failure_before_join_prevents_synthesis(reason):
    with rig(result_reason=reason, result_success=False) as (
        executor,
        starts,
        _,
        _,
        _,
        _,
        _,
        _,
    ):
        with pytest.raises(RuntimeError, match="did not complete"):
            executor.run(WorkflowInput("i", "task"))
        assert not starts["synthesis"].is_set()


def test_ordered_workflow_rejects_the_inputs_placeholder():
    raw = mapping()
    del raw["parallel"]
    raw["entry_step"] = "research"
    raw["transitions"] = [
        {"source": "research", "target": "code"},
        {"source": "code", "target": "analysis"},
        {"source": "analysis", "target": "synthesis"},
    ]
    raw["roles"][0]["input_template"] = "{problem} {inputs}"
    with pytest.raises(ConfigError, match=r"\{inputs\}"):
        parse_workflow_config(raw)


def test_join_inputs_payload_drops_whole_entries_past_the_bound():
    from types import SimpleNamespace

    from alphaapollo.workflows.executor import _MAX_JOIN_INPUTS_BYTES, _join_inputs_payload

    small = {name: SimpleNamespace(final_text="x" * 32) for name in NAMES[:-1]}
    assert set(json.loads(_join_inputs_payload(small))) == set(NAMES[:-1])
    big = {
        name: SimpleNamespace(final_text="y" * (_MAX_JOIN_INPUTS_BYTES // 3)) for name in NAMES[:-1]
    }
    payload = json.loads(_join_inputs_payload(big))
    kept = sorted(name for name in payload if name != "_omitted_producers")
    assert len(kept) == 2 and kept == sorted(set(NAMES[:-1]) - set(payload["_omitted_producers"]))
    assert len(_join_inputs_payload(big).encode()) <= _MAX_JOIN_INPUTS_BYTES
    oversized = {name: SimpleNamespace(final_text="z" * _MAX_JOIN_INPUTS_BYTES) for name in NAMES}
    empty = json.loads(_join_inputs_payload(oversized))
    assert empty == {"_omitted_producers": sorted(NAMES)}


def test_role_admission_cannot_hold_the_generation_resource_it_will_wait_for():
    owner = ResourceOwner({"shared": ResourceLimits(1, 2)})
    try:
        with pytest.raises(ConfigError, match="distinct"):
            WorkflowGenerationBinding(owner, {"a": "shared"}, role_resource="shared")
    finally:
        assert owner.close(3).closed


@pytest.mark.parametrize("different_owner", [False, True])
def test_direct_executor_checks_actual_dispatcher_before_admitting_roles(different_owner):
    with rig(generation_limit=1) as (executor, starts, _, _, _, _, owner, control):
        other = ResourceOwner({"roles": ResourceLimits(1, 1), "generation": ResourceLimits(1, 1)})
        try:
            resource = "generation" if different_owner else "roles"
            binding = WorkflowGenerationBinding(
                other if different_owner else owner,
                {name: resource for name in NAMES},
                role_resource="roles" if different_owner else "generation",
            )
            with pytest.raises(ValueError, match="generation owner or resource"):
                WorkflowExecutor(
                    executor.workflow,
                    executor._runtimes,
                    {},
                    role_binding=binding,
                    execution_control=control,
                )
            assert not any(event.is_set() for event in starts.values())
        finally:
            assert other.close().closed


def test_composed_roles_reject_shared_environment_without_closing_the_first_owner():
    from alphaapollo.workflows.parallel import isolated_environment_factory
    from alphaapollo.workflows.setup.environment import _OwnedEnvironment

    class Environment:
        closed = 0

        def close(self):
            self.closed += 1

    shared = Environment()
    factory = isolated_environment_factory(lambda task: _OwnedEnvironment(shared))
    first = factory(None)
    with pytest.raises(ValueError, match="cannot share"):
        factory(None)
    assert shared.closed == 0
    first.close()
    assert shared.closed == 1


def test_dag_environment_adapter_requires_clean_close_acknowledgement():
    from types import SimpleNamespace

    from alphaapollo.workflows.parallel import isolated_environment_factory
    from alphaapollo.workflows.setup.environment import _OwnedEnvironment

    class Environment:
        _session = SimpleNamespace(cleanup_errors=["constructed cleanup failure"])

        def close(self):
            pass

    # The strict contract is enabled only by DAG composition.
    _OwnedEnvironment(Environment()).close()
    guarded = isolated_environment_factory(lambda task: _OwnedEnvironment(Environment()))
    environment = guarded(None)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cleanup errors"):
            environment.close()


def test_public_run_persists_steps_and_refuses_replay_of_existing_evidence(tmp_path):
    from alphaapollo.workflows.config import parse_run_config
    from alphaapollo.workflows.run import run_workflow
    from tests.integration.workflows.test_main import _run_mapping

    raw = _run_mapping(tmp_path)
    raw["workflow"] = mapping()
    solver = copy.deepcopy(raw["runtimes"]["solver"])
    raw["runtimes"] = {name: copy.deepcopy(solver) for name in NAMES}
    raw["verifiers"] = {}
    config = parse_run_config(raw, base_dir=tmp_path)
    owner = ResourceOwner({"roles": ResourceLimits(3, 8), "generation": ResourceLimits(2, 16)})
    binding = WorkflowGenerationBinding(
        owner,
        {name: "generation" for name in NAMES},
        {name: NativeSchedulingOptions("independent", 1) for name in NAMES},
        role_resource="roles",
    )
    try:
        results = run_workflow(
            config, inputs=[WorkflowInput("input", "task")], generation_binding=binding
        )
        assert results[0].status == "completed"
        assert len(list(config.output.directory.glob("workflow-step-*.json"))) == 4
        with pytest.raises(ConfigError, match="already contains evidence"):
            run_workflow(
                config, inputs=[WorkflowInput("input", "task")], generation_binding=binding
            )
    finally:
        assert owner.close(5).closed


def test_join_rejects_reserved_omission_marker():
    raw = mapping()
    raw["parallel"]["inputs"]["synthesis"]["_omitted_producers"] = "research"
    with pytest.raises(ConfigError, match="_omitted_producers"):
        parse_workflow_config(raw)


def test_role_refuses_tool_turn_requiring_its_own_permit(monkeypatch):
    from alphaapollo.tool_execution.environments.default.parallel import (
        ParallelToolBridge,
        ParallelToolEnvironment,
        ToolInvocationBinding,
        ToolTurnExecutionError,
    )
    from alphaapollo.tool_execution.tools import ToolCatalog, ToolSpec

    class ToolEnvironment(ParallelToolEnvironment):
        def project_response(self, response):
            return {
                "tool_calls": [
                    {"id": name, "function": {"name": name, "arguments": "{}"}}
                    for name in ("first", "second")
                ]
            }

    with rig(limit=1, role_limit=1) as (executor, _, _, _, _, _, owner, control):
        control.deadline = time.monotonic() + 3
        started = []

        def start(request, *args):
            started.append(request.tool_id)
            raise AssertionError("conflicting tool turn must fail before admission")

        bindings = {
            "first": ToolInvocationBinding("generation", start),
            "second": ToolInvocationBinding("roles", start),
        }
        bridge = ParallelToolBridge(
            owner=owner,
            bindings=bindings,
            catalog=ToolCatalog([ToolSpec(name, name, {"type": "object"}) for name in bindings]),
            allowed_tool_ids=tuple(bindings),
            max_tool_calls=2,
        )
        monkeypatch.setattr(
            executor._runtimes["research"],
            "_environment_factory",
            lambda task: ToolEnvironment(tool_bridge=bridge),
        )
        with pytest.raises(ToolTurnExecutionError, match="enclosing role"):
            executor.run(WorkflowInput("input", "task"))
        assert not started and not bridge.handles


def test_run_workflow_drains_parallel_executor_before_returning_on_failure(tmp_path):
    from alphaapollo.tool_execution.environments.base import BaseEnvironment
    from alphaapollo.workflows.config import parse_run_config
    from alphaapollo.workflows.environment_binding import WorkflowEnvironmentBinding
    from alphaapollo.workflows.executor import WorkflowExecutionError
    from alphaapollo.workflows.run import run_workflow

    slow_started = threading.Event()

    class SlowSiblingEnv(BaseEnvironment):
        def __init__(self, name):
            self.name = name

        def init(self, context):
            return EnvironmentInitResult(observation="go")

        def step(self, action):
            if self.name == "code":
                slow_started.set()
                time.sleep(0.25)
                return EnvironmentTransition(
                    observation="code done", reward=0.0, done=True, termination_reason="final"
                )
            slow_started.wait(2)
            return EnvironmentTransition(
                observation="", reward=0.0, done=True, termination_reason="final"
            )

        def project_response(self, response):
            return response.content

        def continuation_messages(self, response, transition):
            return ()

        def close(self):
            pass

    names = ("research", "code", "synthesis")
    config = parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "parallel_drain_on_fail",
                "roles": [{"id": n, "target": n, "system_prompt": n} for n in names],
                "steps": [
                    {"id": n, "kind": "agent", "role": n, "output": n == "synthesis"} for n in names
                ],
                "parallel": {
                    "max_parallel_roles": 2,
                    "inputs": {
                        "research": {},
                        "code": {},
                        "synthesis": {"research": "research", "code": "code"},
                    },
                },
            },
            "dataset": {"path": "unused.jsonl", "format": "jsonl", "input_key": "problem"},
            "runtimes": {
                n: {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {
                            "type": "fake",
                            "options": {"text": "" if n == "research" else n + " result"},
                        },
                        "model": "demo",
                        "max_turns": 1,
                    },
                }
                for n in names
            },
            "verifiers": {},
            "environment": {"type": "provided", "options": {"identity": {"name": "slow-sibling"}}},
            "output": {"directory": str(tmp_path / "run"), "format": "jsonl"},
        }
    )
    owner = ResourceOwner({"roles": ResourceLimits(2, 4), "model": ResourceLimits(2, 8)})
    binding = WorkflowGenerationBinding(
        owner,
        {n: "model" for n in names},
        {n: NativeSchedulingOptions("independent", 1) for n in names},
        role_resource="roles",
    )
    env_binding = WorkflowEnvironmentBinding(
        lambda task: SlowSiblingEnv(task.metadata.get("workflow_step", task.system)),
        (),
        {"name": "slow-sibling"},
    )
    try:
        with pytest.raises(WorkflowExecutionError, match="research"):
            run_workflow(
                config,
                inputs=[WorkflowInput("i1", "task")],
                environment_binding=env_binding,
                generation_binding=binding,
            )
        # Parallel session drained before run_workflow returned.
        assert owner.snapshot()[0].running_operation_ids == ()
    finally:
        assert owner.close(5).closed
