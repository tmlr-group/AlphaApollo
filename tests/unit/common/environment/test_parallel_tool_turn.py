"""Constructed tool adapters exercising real Core admission and settlement."""

import asyncio
import concurrent.futures
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import pytest
from alphacore.execution.cancellation import OperationCancelled, OperationControl
from alphacore.execution.concurrency import ConflictClaim, ResourceLimits, ResourceOwner, Settlement
from alphacore.execution.thread_work import ThreadWork
from alphacore.execution.tools.schemas import ToolCallRecord
from alphacore.generation import GenerationResponse, ToolCall

from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult
from alphaapollo.tool_execution.environments.default.parallel import (
    ParallelToolBridge,
    ParallelToolEnvironment,
    ToolInvocationBinding,
    ToolTurnExecutionError,
)
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog


def action(*ids):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": i,
                "type": "function",
                "function": {"name": "echo", "arguments": json.dumps({"value": n})},
            }
            for n, i in enumerate(ids)
        ],
    }


def until(test):
    end = time.monotonic() + 4
    while not test():
        assert time.monotonic() < end
        time.sleep(0.002)


@contextmanager
def fixture(
    *,
    safe=True,
    claims=(),
    limit=8,
    control=None,
    settlement_gate=None,
    stdout=None,
    cleanup_error=None,
    mismatch=False,
):
    owner = ResourceOwner({"tools": ResourceLimits(2, 8)})
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    starts, releases, finished = {i: threading.Event() for i in ["a", "b"]}, {}, []
    spec = ToolSpec(
        "echo",
        "Echo a number",
        {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )

    def start(request, context, child, operation_id):
        def run(scope):
            scope.check()
            starts[request.call_id].set()
            if request.call_id in releases:
                assert releases[request.call_id].wait(6)
            finished.append(request.call_id)
            response = ToolResponse(
                "wrong" if mismatch else request.call_id,
                request.tool_id,
                stdout=str(request.arguments["value"]) if stdout is None else stdout,
            )
            return ToolBridgeResult(
                request=request,
                response=response,
                record=ToolCallRecord(tool_id=request.tool_id, args=request.arguments),
            )

        work = ThreadWork(operation_id, pool, run, child)
        if settlement_gate is None and cleanup_error is None:
            return work

        class DelayedSettlement:
            async def result(self):
                return await work.result()

            async def settlement(self):
                proof = await work.settlement()
                while settlement_gate is not None and not settlement_gate.is_set():
                    await asyncio.sleep(0.002)
                return (
                    proof
                    if cleanup_error is None
                    else replace(proof, cleanup_errors=(cleanup_error,))
                )

            def request_cancel(self, reason):
                work.request_cancel(reason)

        return DelayedSettlement()

    binding = ToolInvocationBinding("tools", start, claims, concurrent_safe=safe)
    bridge = ParallelToolBridge(
        owner=owner,
        bindings={"echo": binding},
        catalog=ToolCatalog([spec]),
        allowed_tool_ids=["echo"],
        max_tool_calls=limit,
        control=control,
    )
    try:
        yield bridge, starts, releases, finished
    finally:
        if settlement_gate is not None:
            settlement_gate.set()
        for event in releases.values():
            event.set()
        until(lambda: all(h.settlement_done for h in bridge.handles))
        if cleanup_error is not None:
            with pytest.raises(ToolTurnExecutionError):
                bridge.close()
        else:
            until(lambda: bridge.cleanup_report().closed)
            bridge.close()
        pool.shutdown(wait=True)
        assert owner.close(3).closed


def context():
    return ExecutionContext(session_id="session", actor="solver", timeout_s=3)


def test_tools_overlap_but_results_keep_declaration_order():
    with fixture() as (bridge, starts, releases, finished):
        releases["a"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(bridge.dispatch, action("a", "b"), context())
            try:
                assert starts["a"].wait(3) and starts["b"].wait(3)
                until(lambda: finished == ["b"])
                assert not future.done()
            finally:
                releases["a"].set()
            result = future.result(3)
        assert [r.request.call_id for r in result.invocations] == ["a", "b"]
        assert result.requested_calls == result.charged_calls == 2
        assert all(r.attempted for r in result.invocations)


@pytest.mark.parametrize("safe,claims", [(False, ()), (True, (ConflictClaim("workspace"),))])
def test_session_and_resource_conflicts_serialize(safe, claims):
    with fixture(safe=safe, claims=claims) as (bridge, starts, releases, finished):
        releases["a"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(bridge.dispatch, action("a", "b"), context())
            try:
                assert starts["a"].wait(3)
                assert not starts["b"].is_set()
            finally:
                releases["a"].set()
            future.result(3)
        assert finished == ["a", "b"]


@pytest.mark.parametrize("kind", ["budget", "arguments", "permission", "duplicate", "actor"])
def test_complete_turn_preflight_prevents_partial_execution(kind):
    with fixture(limit=1 if kind == "budget" else 8) as (bridge, starts, _, _):
        payload = action("a", "b")
        if kind == "arguments":
            payload["tool_calls"][1]["function"]["arguments"] = '{"value":"wrong"}'
        if kind == "permission":
            bridge.allowed = frozenset()
        if kind == "duplicate":
            payload["tool_calls"][1]["id"] = "a"
        if kind == "duplicate":
            with pytest.raises(ToolTurnExecutionError):
                bridge.dispatch(payload, context())
        else:
            invocation_context = (
                context() if kind != "actor" else replace(context(), actor="intruder")
            )
            result = bridge.dispatch(payload, invocation_context)
            assert all(not r.attempted and r.error is not None for r in result.invocations)
        assert bridge.requested_calls == 2
        assert not any(e.is_set() for e in starts.values())


def test_cancellation_retains_local_work_until_actual_completion():
    control = OperationControl("parent")
    with fixture(control=control) as (bridge, starts, releases, _):
        releases["a"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(bridge.dispatch, action("a"), context())
            try:
                assert starts["a"].wait(3)
                control.cancel()
                with pytest.raises(ToolTurnExecutionError):
                    future.result(3)
                assert not bridge.cleanup_report().closed
                with pytest.raises(ToolTurnExecutionError):
                    bridge.close()
            finally:
                releases["a"].set()


def test_native_environment_retains_plural_evidence_and_all_tool_messages():
    with fixture() as (bridge, _, _, _):
        env = ParallelToolEnvironment(tool_bridge=bridge)
        env.init(EnvironmentContext(session_id="s", actor="solver", user_prompt="task"))
        response = GenerationResponse(
            "r",
            "",
            tool_calls=(ToolCall("a", "echo", '{"value":0}'), ToolCall("b", "echo", '{"value":1}')),
        )
        transition = env.step(env.project_response(response))
        assert transition.metadata["tool_invocations_schema_version"] == 2
        assert transition.metadata["attempted_calls"] == 2
        assert "tool_request" not in transition.metadata
        messages = env.continuation_messages(response, transition)
        assert [m["tool_call_id"] for m in messages[1:]] == ["a", "b"]
        assert len(messages[0]["tool_calls"]) == 2
        env.close()


def test_over_budget_malformed_arguments_preserve_original_continuation_ids():
    with fixture(limit=1) as (bridge, starts, _, _):
        env = ParallelToolEnvironment(tool_bridge=bridge)
        env.init(EnvironmentContext(session_id="s", actor="solver", user_prompt="task"))
        response = GenerationResponse(
            "r",
            "",
            tool_calls=(
                ToolCall("a", "echo", "invalid JSON"),
                ToolCall("b", "echo", '{"value":1}'),
            ),
        )
        transition = env.step(env.project_response(response))
        messages = env.continuation_messages(response, transition)
        assert [m["tool_call_id"] for m in messages[1:]] == ["a", "b"]
        assert transition.metadata["attempted_calls"] == 0
        assert all(
            row["tool_error"]["code"] == "tool_budget_exhausted"
            for row in transition.metadata["tool_invocations"]
        )
        assert not any(event.is_set() for event in starts.values())
        env.close()


def test_result_arrival_does_not_release_permit_or_allow_next_turn():
    gate = threading.Event()
    with fixture(settlement_gate=gate) as (bridge, starts, _, _):
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(bridge.dispatch, action("a"), context())
            assert starts["a"].wait(3)
            until(lambda: len(bridge.retained_results()) == 1)
            assert not future.done() and not bridge.cleanup_report().closed
            with pytest.raises(ToolTurnExecutionError):
                bridge.close()
            with pytest.raises(ToolTurnExecutionError):
                future.result(3)
            assert not bridge.cleanup_report().closed
            gate.set()
            until(lambda: bridge.cleanup_report().closed)


def test_deadline_includes_conflict_queue_and_retains_late_audit_fact():
    with fixture(safe=False) as (bridge, starts, releases, _):
        releases["a"] = threading.Event()
        short = ExecutionContext(session_id="s", actor="solver", timeout_s=0.1)
        with pytest.raises(ToolTurnExecutionError) as caught:
            bridge.dispatch(action("a", "b"), short)
        assert starts["a"].is_set() and not starts["b"].is_set()
        assert not caught.value.cleanup_report.closed
        releases["a"].set()
        until(lambda: bridge.cleanup_report().closed)
        until(lambda: len(bridge.retained_results()) == 1)
        assert next(iter(bridge.retained_results().values())).record is not None


def test_rejections_consume_request_budget_across_turns():
    with fixture(limit=2) as (bridge, starts, _, _):
        bad = action("a", "b")
        bad["tool_calls"][1]["function"]["arguments"] = "invalid JSON"
        result = bridge.dispatch(bad, context())
        assert all(not r.attempted for r in result.invocations)
        result = bridge.dispatch(action("a"), context())
        assert result.invocations[0].error.code == "tool_budget_exhausted"
        assert bridge.requested_calls == 3 and bridge.charged_calls == 2
        assert not any(event.is_set() for event in starts.values())


def test_wrong_binding_identity_is_infrastructure_failure():
    with fixture(mismatch=True) as (bridge, _, _, _):
        with pytest.raises(ToolTurnExecutionError, match="identity"):
            bridge.dispatch(action("a"), context())


def test_cleanup_failure_stops_turn_and_retains_attempted_evidence():
    failure = RuntimeError("constructed cleanup failure")
    with fixture(cleanup_error=failure) as (bridge, _, _, _):
        with pytest.raises(ToolTurnExecutionError):
            bridge.dispatch(action("a"), context())
        until(lambda: all(h.settlement_done for h in bridge.handles))
        report = bridge.cleanup_report()
        assert not report.closed and not report.unresolved_operation_ids
        assert report.cleanup_errors[0].error is failure
        assert len(bridge.retained_results()) == 1


def test_plural_observations_and_continuations_reuse_existing_redaction():
    secret = "api_key=constructed-secret"
    with fixture(stdout=secret) as (bridge, _, _, _):
        env = ParallelToolEnvironment(tool_bridge=bridge)
        env.init(EnvironmentContext(session_id="s", actor="solver", user_prompt="task"))
        response = GenerationResponse("r", "", tool_calls=(ToolCall("a", "echo", '{"value":0}'),))
        transition = env.step(env.project_response(response))
        messages = env.continuation_messages(response, transition)
        assert "constructed-secret" not in transition.observation
        assert "constructed-secret" not in messages[1]["content"]
        assert "credential" in transition.metadata["observation"]["contamination_flags"]
        env.close()


@pytest.mark.parametrize("provided", [False, True])
def test_native_initialization_binds_trajectory_stop_to_active_tool_turn(provided):
    from alphaapollo.native_runtime import AgentTask
    from alphaapollo.reasoning.agents.environment_lifecycle import invoke_environment_init
    from alphaapollo.workflows.environment_binding import WorkflowEnvironmentBinding

    control = OperationControl("trajectory")
    with fixture() as (bridge, starts, releases, _):
        env = ParallelToolEnvironment(tool_bridge=bridge)
        task = AgentTask("task", "system", "prompt", tools=("echo",), metadata={"actor": "solver"})
        if provided:
            env = WorkflowEnvironmentBinding.for_environment(
                env, tool_specs=bridge.tool_specs(), identity={"kind": "test"}
            ).owned_factory()(task)
        invoke_environment_init(
            env,
            task,
            seed=None,
            execution_control=control,
        )
        releases["a"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(env.step, action("a"))
            assert starts["a"].wait(3)
            control.cancel()
            with pytest.raises(ToolTurnExecutionError):
                future.result(3)
            assert not bridge.cleanup_report().closed
            releases["a"].set()
        until(lambda: bridge.cleanup_report().closed)
        env.close()


@pytest.mark.parametrize("mode", ["batch_rounds", "independent"])
def test_native_rollout_continues_only_after_ordered_plural_tool_messages(mode):
    from alphacore.generation import (
        BackendCapabilities,
        GenerationBackend,
        GenerationDispatchCapabilities,
        GenerationDispatcher,
    )

    from alphaapollo.native_runtime import (
        AgentTask,
        AlphaApolloAgentRuntime,
        NativeSchedulingOptions,
    )

    class Model(GenerationBackend):
        requests = []

        @property
        def capabilities(self):
            return BackendCapabilities(True, True, False, "local_engine")

        @property
        def dispatch_capabilities(self):
            return GenerationDispatchCapabilities("thread", 1)

        def _generate_batch(self, requests):
            results = []
            for request in requests:
                self.requests.append(request)
                calls = (
                    ()
                    if len(self.requests) > 1
                    else (
                        ToolCall("a", "echo", '{"value":0}'),
                        ToolCall("b", "echo", '{"value":1}'),
                    )
                )
                results.append(
                    GenerationResponse(
                        request.request_id,
                        "answer" if not calls else "",
                        request.group_id,
                        request.sample_id,
                        tool_calls=calls,
                    )
                )
            return results

    with fixture() as (bridge, starts, releases, _):
        owner = ResourceOwner({"model": ResourceLimits(1, 2)})
        model = Model()
        spec = bridge.tool_specs()[0]
        dispatcher = GenerationDispatcher(model, owner=owner, resource="model")
        runtime = AlphaApolloAgentRuntime(
            dispatcher.backend if mode == "independent" else model,
            model="model",
            environment_factory=lambda task: ParallelToolEnvironment(tool_bridge=bridge),
            scheduling=NativeSchedulingOptions(mode, 1 if mode == "independent" else None),
            generation_dispatcher=dispatcher if mode == "independent" else None,
            tools=(spec.to_openai_tool(),),
            max_turns=3,
        )
        releases["a"] = threading.Event()
        try:
            with concurrent.futures.ThreadPoolExecutor(1) as caller:
                future = caller.submit(
                    runtime.run_batch,
                    [
                        AgentTask(
                            "t",
                            "system",
                            "prompt",
                            tools=("echo",),
                            metadata={"actor": "solver"},
                        )
                    ],
                )
                try:
                    assert starts["a"].wait(3) and starts["b"].wait(3)
                    assert len(model.requests) == 1
                finally:
                    releases["a"].set()
                result = future.result(4)[0]
            assert len(result.turns) == 2
            assert [
                m["tool_call_id"] for m in model.requests[1].messages if m["role"] == "tool"
            ] == ["a", "b"]
            assert result.turns[0].environment_transition.metadata["attempted_calls"] == 2
            from alphaapollo.records.workflow.storage import agent_trajectory_record

            durable = json.loads(json.dumps(agent_trajectory_record(result)))
            rows = durable["turns"][0]["environment_transition"]["metadata"]["tool_invocations"]
            assert [r["call_id"] for r in rows] == ["a", "b"]
            assert all("tool_record" in r for r in rows)
        finally:
            runtime.close(3)
            assert dispatcher.close(3).closed
            assert owner.close(3).closed


@contextmanager
def timeout_fixture(gates, *, safe=False):
    """A trusted binding that honors its bounded timeout with exit 124."""
    owner = ResourceOwner({"tools": ResourceLimits(2, 8)})
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    spec = ToolSpec(
        "echo",
        "Echo a number",
        {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )

    def start(request, context, child, operation_id):
        def run(scope):
            scope.check()
            budget = 6.0 if context.timeout_s is None else context.timeout_s
            completed = gates[request.call_id].wait(budget) if request.call_id in gates else True
            response = ToolResponse(
                request.call_id,
                request.tool_id,
                stdout="ok" if completed else "",
                exit_code=0 if completed else 124,
            )
            return ToolBridgeResult(
                request=request,
                response=response,
                record=ToolCallRecord(tool_id=request.tool_id, args=request.arguments),
            )

        return ThreadWork(operation_id, pool, run, child)

    bridge = ParallelToolBridge(
        owner=owner,
        bindings={"echo": ToolInvocationBinding("tools", start, concurrent_safe=safe)},
        catalog=ToolCatalog([spec]),
        allowed_tool_ids=["echo"],
        max_tool_calls=8,
    )
    try:
        yield bridge
    finally:
        for gate in gates.values():
            gate.set()
        until(lambda: bridge.cleanup_report().closed)
        bridge.close()
        pool.shutdown(wait=True)
        assert owner.close(3).closed


def test_tool_timeout_is_model_visible_not_an_infrastructure_failure():
    gates = {"a": threading.Event()}
    with timeout_fixture(gates) as bridge:
        result = bridge.dispatch(
            action("a"), ExecutionContext(session_id="s", actor="solver", timeout_s=0.15)
        )
        invocation = result.invocations[0]
        assert invocation.attempted and invocation.response.exit_code == 124
        assert bridge.cleanup_report().closed


def test_serialized_siblings_each_receive_their_own_timeout_result():
    gates = {"b": threading.Event()}
    with timeout_fixture(gates) as bridge:
        result = bridge.dispatch(
            action("a", "b"), ExecutionContext(session_id="s", actor="solver", timeout_s=0.3)
        )
        exits = {r.request.call_id: r.response.exit_code for r in result.invocations}
        assert exits == {"a": 0, "b": 124}
        assert bridge.cleanup_report().closed


def test_serialized_sibling_retains_settlement_grace_after_slow_predecessor():
    gates = {"a": threading.Event(), "b": threading.Event()}
    release_a = threading.Timer(0.65, gates["a"].set)
    release_a.start()
    try:
        with timeout_fixture(gates) as bridge:
            result = bridge.dispatch(
                action("a", "b"), ExecutionContext(session_id="s", actor="solver", timeout_s=1.0)
            )
            exits = {r.request.call_id: r.response.exit_code for r in result.invocations}
            assert exits == {"a": 0, "b": 124}
            assert bridge.cleanup_report().closed
    finally:
        release_a.cancel()


@pytest.mark.parametrize("error", [OperationCancelled("cancelled"), RuntimeError("boom")])
def test_factory_failure_retains_exclusive_claim_until_work_is_confirmed_done(error):
    with fixture() as (template, starts, _, _), concurrent.futures.ThreadPoolExecutor(2) as pool:
        released = threading.Event()
        running = threading.Event()

        def side_effect():
            running.set()
            released.wait(5)

        def start(request, context, child, operation_id):
            if request.call_id == "a":
                work.append(pool.submit(side_effect))
                raise error
            return template.bindings["echo"].start(request, context, child, operation_id)

        work = []
        binding = ToolInvocationBinding("tools", start)
        options = dict(
            owner=template.owner,
            bindings={"echo": binding},
            catalog=template.catalog,
            allowed_tool_ids=["echo"],
            max_tool_calls=8,
        )
        first, second = ParallelToolBridge(**options), ParallelToolBridge(**options)
        try:
            with pytest.raises(ToolTurnExecutionError) as caught:
                first.dispatch(action("a"), context())
            assert caught.value.__cause__ is error and running.wait(2)
            (handle,) = first.handles
            assert template.owner.snapshot()[0].unknown_operation_ids == (handle.operation_id,)
            later = pool.submit(second.dispatch, action("b"), context())
            until(lambda: template.owner.snapshot()[0].pending_operation_ids)
            assert not starts["b"].is_set()
        finally:
            released.set()
            work[0].result(2)
            template.owner.reconcile(Settlement(handle.operation_id, "failed", "worker joined"))
        assert later.result(2).invocations[0].response.exit_code == 0
        assert first.cleanup_report().cleanup_errors[0].error is error
        second.close()


def test_unsettled_timeout_failure_keeps_runtime_usable_for_later_batches():
    from alphacore.generation import (
        BackendCapabilities,
        GenerationBackend,
        GenerationDispatchCapabilities,
        GenerationDispatcher,
    )

    from alphaapollo.native_runtime import (
        AgentTask,
        AlphaApolloAgentRuntime,
        NativeSchedulingOptions,
    )

    class Model(GenerationBackend):
        @property
        def capabilities(self):
            return BackendCapabilities(True, True, False, "local_engine")

        @property
        def dispatch_capabilities(self):
            return GenerationDispatchCapabilities("thread", 1)

        def _generate_batch(self, requests):
            out = []
            for r in requests:
                first = not any(m.get("role") == "tool" for m in r.messages)
                calls = (ToolCall("a", "echo", '{"value":0}'),) if first else ()
                out.append(
                    GenerationResponse(
                        r.request_id,
                        "" if calls else "answer",
                        r.group_id,
                        r.sample_id,
                        tool_calls=calls,
                    )
                )
            return out

    with fixture() as (first, starts, releases, _), fixture() as (second, _, _, _):
        owner = ResourceOwner({"model": ResourceLimits(1, 2)})
        dispatcher = GenerationDispatcher(Model(), owner=owner, resource="model")
        spec = first.tool_specs()[0]
        environments = iter([first, second])
        runtime = AlphaApolloAgentRuntime(
            dispatcher.backend,
            model="model",
            environment_factory=lambda task: ParallelToolEnvironment(
                tool_bridge=next(environments), tool_timeout_s=0.2
            ),
            scheduling=NativeSchedulingOptions("independent", 1),
            generation_dispatcher=dispatcher,
            tools=(spec.to_openai_tool(),),
            max_turns=3,
        )
        releases["a"] = threading.Event()
        timer = threading.Timer(1.0, releases["a"].set)
        timer.start()
        try:
            task = AgentTask("t", "system", "prompt", tools=("echo",), metadata={"actor": "solver"})
            # The binding overruns its bounded timeout and Core stops the turn;
            # slot cleanup waits for real settlement before the runtime is reused.
            with pytest.raises(ToolTurnExecutionError):
                runtime.run_batch([task])
            until(lambda: first.cleanup_report().closed)
            assert runtime.cleanup_report.closed
            result = runtime.run_batch([task])
            assert [t.environment_transition.observation for t in result[0].turns][-1] == "answer"
            assert second.requested_calls == 1
            runtime.close(3)
        finally:
            timer.cancel()
            releases["a"].set()
            assert dispatcher.close(3).closed
            assert owner.close(3).closed


def test_workflow_projection_reports_each_v2_invocation_by_call_id():
    from alphaapollo.records.trajectory.events import TrajectoryEventType
    from alphaapollo.workflows.data import _tool_event_payloads

    calls = {
        "tool_calls": [
            {"id": "a", "function": {"name": "echo", "arguments": '{"value":0}'}},
            {"id": "b", "function": {"name": "echo", "arguments": '{"value":1}'}},
        ]
    }
    meta = {
        "tool_invocations_schema_version": 2,
        "tool_invocations": [
            {
                "index": 0,
                "call_id": "a",
                "tool_request": {"call_id": "a", "tool_id": "echo", "arguments": {"value": 0}},
                "tool_response": {"call_id": "a", "tool_id": "echo", "exit_code": 0},
            },
            {
                "index": 1,
                "call_id": "b",
                "tool_request": {"call_id": "b", "tool_id": "echo", "arguments": {"value": 1}},
                "tool_response": {"call_id": "b", "tool_id": "echo", "exit_code": 1},
                "tool_error": {
                    "stage": "execute",
                    "code": "nonzero_exit",
                    "message": "tool exited with code 1",
                    "attempted": True,
                },
            },
        ],
    }
    events = _tool_event_payloads(
        calls, {"metadata": meta}, role="solver", round_index=0, turn_index=0
    )
    assert [(kind, payload["response"]["call_id"]) for kind, payload in events] == [
        (TrajectoryEventType.TOOL_CALLED, "a"),
        (TrajectoryEventType.TOOL_FAILED, "b"),
    ]
    failed = events[1][1]
    assert failed["stage"] == "execute" and failed["code"] == "nonzero_exit"


def test_workflow_projection_keeps_singular_v1_events_unchanged():
    from alphaapollo.records.trajectory.events import TrajectoryEventType
    from alphaapollo.workflows.data import _tool_event_payloads

    calls = {"tool_calls": [{"id": "a", "function": {"name": "echo", "arguments": "{}"}}]}
    transition = {
        "metadata": {
            "tool_request": {"call_id": "a", "tool_id": "echo", "arguments": {}},
            "tool_response": {"call_id": "a", "tool_id": "echo", "exit_code": 0},
        }
    }
    events = _tool_event_payloads(calls, transition, role="solver", round_index=0, turn_index=0)
    assert len(events) == 1
    kind, payload = events[0]
    assert kind is TrajectoryEventType.TOOL_CALLED
    assert payload["request"]["call_id"] == "a" and payload["response"]["exit_code"] == 0


def test_workspace_and_session_stay_owned_until_pending_tool_settles():
    from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending
    from alphaapollo.tool_execution.workspace import WorkspaceLease

    cleanup = []

    class Provider:
        def acquire(self, **kwargs):
            return WorkspaceLease("test-workspace", lambda: cleanup.append("workspace"))

    with fixture() as (bridge, starts, releases, _):
        env = ParallelToolEnvironment(
            tool_bridge=bridge,
            workspace_provider=Provider(),
            cleanup=lambda session: cleanup.append("session"),
        )
        env.init(session_id="session", actor="solver")
        releases["a"] = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            turn = caller.submit(env.step, action("a"))
            assert starts["a"].wait(2)
            try:
                with pytest.raises(EnvironmentCleanupPending) as waiting:
                    env.close()
                with pytest.raises(ToolTurnExecutionError):
                    turn.result(2)
                assert cleanup == [] and env.session.state.value != "closed"
            finally:
                releases["a"].set()
            waiting.value.finish(env.close)
        env.close()
        assert cleanup == ["session", "workspace"] and env.session.state.value == "closed"


def test_task_view_projects_v2_call_outcomes():
    from alphaapollo.task_service.tasks.projections import tool_projection

    with fixture() as (bridge, _, _, _):
        env = ParallelToolEnvironment(tool_bridge=bridge)
        env.init(session_id="session", actor="solver")
        calls = action("a", "b")
        transition = env.step(calls)
        view = tool_projection(calls, {"metadata": transition.metadata})
        assert [(r["call_id"], r["status"]) for r in view] == [
            ("a", "completed"),
            ("b", "completed"),
        ]
        env.close()


def test_batch_rounds_finishes_deferred_cleanup_on_the_environment_thread():
    from alphaapollo.native_runtime import AgentTask
    from alphaapollo.reasoning.agents.alphaapollo_agent_runtime import _PerSlotEnvironmentBatch
    from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending
    from alphaapollo.tool_execution.workspace import WorkspaceLease
    from alphaapollo.workflows.environment_binding import WorkflowEnvironmentBinding

    threads = []

    class Provider:
        def acquire(self, **kwargs):
            threads.append(threading.get_ident())
            return WorkspaceLease("test-workspace", lambda: threads.append(threading.get_ident()))

    with fixture() as (bridge, starts, releases, _):
        factory = WorkflowEnvironmentBinding(
            lambda task: ParallelToolEnvironment(tool_bridge=bridge, workspace_provider=Provider()),
            bridge.tool_specs(),
            {"name": "parallel-tools"},
        ).owned_factory()
        control = OperationControl("batch-test")
        task = AgentTask("t", "system", "prompt", tools=("echo",), metadata={"actor": "solver"})
        batch = _PerSlotEnvironmentBatch([task], factory, seed=None, execution_control=control)
        batch.init([task])
        releases["a"] = threading.Event()
        try:
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                step = pool.submit(batch.step, [action("a")], [True])
                assert starts["a"].wait(3)
                control.cancel()
                with pytest.raises(ToolTurnExecutionError):
                    step.result(3)
            with pytest.raises(EnvironmentCleanupPending) as pending:
                batch.close()
            assert len(threads) == 1
        finally:
            releases["a"].set()
        pending.value.cleanup_future.result(3)
        assert len(threads) == 2 and threads[0] == threads[1]
