"""Event-gated rollout contracts with real Core admission and constructed providers."""

import asyncio
import concurrent.futures
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from alphacore.execution.concurrency import ResourceLimits, ResourceOwner, Settlement
from alphacore.generation import (
    BackendCapabilities,
    GenerationBackend,
    GenerationDispatchCapabilities,
    GenerationDispatcher,
    GenerationResponse,
    Provenance,
)

from alphaapollo.native_runtime import (
    AgentTask,
    AlphaApolloAgentRuntime,
    NativeCleanupError,
    NativeSchedulingOptions,
)
from alphaapollo.tool_execution.control import RunControl
from alphaapollo.tool_execution.environments.base import EnvironmentInitResult as Init
from alphaapollo.tool_execution.environments.base import EnvironmentTransition as Transition


def until(predicate):
    deadline = time.monotonic() + 4
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.002)


class Events(dict):
    def __missing__(self, key):
        return self.setdefault(key, threading.Event())


class Fixture:
    def __init__(self):
        self.events = Events()
        self.gates = {}
        self.failures = {}
        self.log = []
        self.requests = []
        self.contexts = []
        self.lock = threading.Lock()
        self.live = self.peak = 0
        self.turns = 2
        self.remote = False
        self.version = "v1"
        self.close_error = None

    def mark(self, key):
        with self.lock:
            self.log.append((key, threading.get_ident()))
            self.events[key].set()
        gate = self.gates.get(key)
        if gate is not None:
            assert gate.wait(6), f"fixture gate not released: {key}"
        error = self.failures.get(key)
        if error is not None:
            raise error

    def release(self):
        for gate in self.gates.values():
            gate.set()


class Model(GenerationBackend):
    def __init__(self, fixture):
        self.f = fixture
        self.closed = 0

    @property
    def capabilities(self):
        return BackendCapabilities(
            True, True, False, "remote_engine" if self.f.remote else "local_engine"
        )

    @property
    def dispatch_capabilities(self):
        return GenerationDispatchCapabilities("thread", 4, remote=self.f.remote)

    @property
    def current_provenance(self):
        return Provenance("model", "fixture-tokenizer", self.f.version)

    def _generate_batch(self, requests):
        responses = []
        for request in requests:
            with self.f.lock:
                self.f.requests.append(request)
            self.f.mark("generation:" + request.request_id)
            responses.append(
                GenerationResponse(
                    request.request_id,
                    "answer:" + request.request_id,
                    request.group_id,
                    request.sample_id,
                    prompt_token_ids=(10, 11),
                    response_token_ids=(12,),
                    response_logprobs=(-0.25,),
                    provenance=self.current_provenance,
                )
            )
        return responses

    def close(self):
        self.closed += 1


class Environment:
    def __init__(self, task, fixture):
        self.task, self.f = task, fixture
        self.thread = threading.get_ident()
        self.steps = 0
        self.touch("create")
        with self.f.lock:
            self.f.live += 1
            self.f.peak = max(self.f.peak, self.f.live)

    def touch(self, stage):
        assert threading.get_ident() == self.thread
        self.f.mark(f"{stage}:{self.task.task_id}")

    def init(self, context):
        self.touch("init")
        self.f.contexts.append(context)
        return Init(context.user_prompt, {"task_id": context.task_id})

    def project_response(self, response):
        self.touch("project")
        return response

    def step(self, action):
        self.touch("step" + str(self.steps))
        self.steps += 1
        done = self.steps >= self.f.turns
        return Transition(
            "observation",
            0.0,
            done,
            termination_reason="model_output" if done else None,
            metadata={},
        )

    def continuation_messages(self, response, transition):
        self.touch("continue")
        return [
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": transition.observation},
        ]

    def terminate(self, reason):
        self.touch("terminate")

    def close(self):
        self.touch("close")
        if self.f.close_error is not None:
            raise self.f.close_error
        with self.f.lock:
            self.f.live -= 1


def tasks(*names):
    return [AgentTask(name, "system", name) for name in names]


@contextmanager
def rig(
    f=None,
    *,
    window=2,
    limit=2,
    pending=8,
    control=None,
    max_turns=3,
    cleanup_timeout=0.15,
    environment_type=Environment,
    tools=(),
):
    f = f or Fixture()
    owner = ResourceOwner({"policy": ResourceLimits(limit, pending)})
    raw = Model(f)
    dispatcher = GenerationDispatcher(raw, owner=owner, resource="policy", owns_backend=True)
    events, timings = [], []
    runtime = AlphaApolloAgentRuntime(
        dispatcher.backend,
        model="model",
        generation_dispatcher=dispatcher,
        scheduling=NativeSchedulingOptions("independent", window, cleanup_timeout),
        environment_factory=lambda task: environment_type(task, f),
        tools=tools,
        execution_control=control,
        max_turns=max_turns,
        seed=37,
        event_observer=events.append,
        observer=timings.append,
    )
    try:
        yield f, runtime, owner, raw, events, timings
    finally:
        f.release()
        for operation_id in owner.snapshot()[0].unknown_operation_ids:
            owner.reconcile(Settlement(operation_id, "failed", "constructed provider ended"))
        if f.close_error is not None and runtime.cleanup_report is not None:
            for operation_id in runtime.cleanup_report.unresolved_operation_ids:
                runtime.reconcile_environment_cleanup(
                    Settlement(operation_id, "failed", "fixture repaired Environment cleanup")
                )
        try:
            runtime.close(4)
        except NativeCleanupError:
            assert f.close_error is not None
        assert dispatcher.close(4).closed
        assert owner.close(4).closed


@pytest.mark.parametrize("obstacle", ["generation:b:0", "step0:b", "init:b"])
def test_fast_slot_advances_while_sibling_stage_is_blocked(obstacle):
    f = Fixture()
    f.gates[obstacle] = threading.Event()
    with rig(f) as (_, runtime, _, _, events, timings):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a", "b"))
            try:
                assert f.events[obstacle].wait(3)
                assert f.events["generation:a:1"].wait(3)
                assert not f.gates[obstacle].is_set()
            finally:
                f.release()
            results = future.result(timeout=4)
        assert [r.task_id for r in results] == ["a", "b"]
        assert [len(r.turns) for r in results] == [2, 2]
        assert all(r.turns[0].generation_response.is_trainable for r in results)
        assert all(r.turns[0].generation_response.response_token_ids == (12,) for r in results)
        assert all(r.metadata["native_scheduling"]["mode"] == "independent" for r in results)
        assert all(len(t.tasks) == 1 for t in timings)
        for event in events:
            assert event["task_id"] in {"a", "b"}
            assert event["turn_index"] == int(event["request_id"].rsplit(":", 1)[1])
        threads = defaultdict(set)
        for key, thread in f.log:
            if not key.startswith("generation:"):
                threads[key.rsplit(":", 1)[1]].add(thread)
        assert all(len(ids) == 1 for ids in threads.values())
        assert Counter(key for key, _ in f.log)["close:a"] == 1
        assert runtime.cleanup_report.closed


def test_trajectory_window_admits_lazily_and_releases_before_replacement():
    f = Fixture()
    f.turns = 1
    f.gates = {"generation:" + name + ":0": threading.Event() for name in ("a", "b")}
    with rig(f, window=2, limit=1) as (_, runtime, owner, _, _, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a", "b", "c", "d", "e"))
            try:
                until(
                    lambda: (
                        f.events["generation:a:0"].is_set() or f.events["generation:b:0"].is_set()
                    )
                )
                assert f.events["init:a"].wait(3)
                assert f.events["init:b"].wait(3)
                until(lambda: len(owner.snapshot()[0].pending_operation_ids) == 1)
                assert len(owner.snapshot()[0].running_operation_ids) == 1
                assert (
                    sum(f.events["generation:" + name + ":0"].is_set() for name in ("a", "b")) == 1
                )
                assert {key for key, _ in f.log if key.startswith("create:")} == {
                    "create:a",
                    "create:b",
                }
            finally:
                f.release()
            assert len(future.result(timeout=4)) == 5
        assert f.peak == 2 and f.live == 0


def test_commit_failure_stops_next_turn_and_keeps_observed_turn_fact():
    failure = RuntimeError("commit failed")

    class Control(RunControl):
        def commit_turn(self, turn, messages):
            raise failure

    with rig(control=Control()) as (f, runtime, _, _, _, _):
        with pytest.raises(RuntimeError) as caught:
            runtime.run_batch(tasks("a"))
        assert caught.value is failure
        assert [r.request_id for r in f.requests] == ["a:0"]
        assert len(runtime.last_rollout_turns[0][1]) == 1
        assert caught.value.native_rollout_turns == runtime.last_rollout_turns
        assert runtime.cleanup_report.closed


@pytest.mark.parametrize("failure", [ValueError("generation failed"), KeyboardInterrupt()])
def test_fail_fast_retains_running_environment_and_rejects_reentry_until_closed(failure):
    f = Fixture()
    f.gates = {key: threading.Event() for key in ("generation:a:0", "step0:b")}
    f.failures["generation:a:0"] = failure
    with rig(f) as (_, runtime, _, _, _, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a", "b"))
            try:
                assert f.events["step0:b"].wait(3)
                f.gates["generation:a:0"].set()
                with pytest.raises(type(failure)) as caught:
                    future.result(timeout=3)
                assert caught.value is failure
                assert caught.value.native_cleanup_report.unresolved_operation_ids
                assert not f.events["close:b"].is_set()
                with pytest.raises(NativeCleanupError):
                    runtime.run_batch(tasks("new"))
                assert not f.events["generation:b:1"].is_set()
            finally:
                f.release()
            until(lambda: runtime.cleanup_report.closed)
        assert Counter(key for key, _ in f.log)["terminate:b"] == 1
        assert Counter(key for key, _ in f.log)["close:b"] == 1


def test_async_caller_cancellation_retains_work_and_does_not_close_shared_backend():
    f = Fixture()
    f.gates["step0:a"] = threading.Event()
    with rig(f) as (_, runtime, _, raw, _, _):

        async def run():
            pending = asyncio.create_task(runtime.arun_batch(tasks("a")))
            while not f.events["step0:a"].is_set():
                await asyncio.sleep(0.002)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert not runtime.cleanup_report.closed and raw.closed == 0
            assert not f.events["close:a"].is_set()
            f.release()

        asyncio.run(run())
        until(lambda: runtime.cleanup_report.closed)
        assert not f.events["generation:a:1"].is_set()


def test_unknown_remote_generation_retains_runtime_and_model_capacity_until_proof():
    f = Fixture()
    f.remote = True
    failure = TimeoutError("remote state unknown")
    f.failures["generation:a:0"] = failure
    with rig(f, limit=1) as (_, runtime, owner, raw, _, _):
        with pytest.raises(TimeoutError) as caught:
            runtime.run_batch(tasks("a"))
        assert caught.value is failure
        unknown = owner.snapshot()[0].unknown_operation_ids
        assert len(unknown) == 1
        assert runtime.cleanup_report.unresolved_operation_ids == unknown
        with pytest.raises(NativeCleanupError):
            runtime.run_batch(tasks("new"))
        assert raw.closed == 0
        owner.reconcile(Settlement(unknown[0], "failed", "fixture confirmed provider stopped"))
        until(lambda: runtime.cleanup_report.closed)


def test_max_turns_affinity_seed_and_honest_cleanup_failure():
    f = Fixture()
    f.close_error = RuntimeError("environment close failed")
    with rig(f, max_turns=1) as (_, runtime, _, _, _, _):
        with pytest.raises(RuntimeError) as caught:
            runtime.run_batch(tasks("a"))
        assert caught.value is f.close_error
        assert runtime.cleanup_report.cleanup_errors[0].error is f.close_error
        assert not runtime.cleanup_report.closed
        assert f.contexts[0].seed == 37
        assert f.requests[0].provider_options["seed"] == 37
        assert Counter(key for key, _ in f.log)["terminate:a"] == 1


def test_weights_change_during_environment_work_is_rejected_before_next_generation():
    f = Fixture()
    f.gates["step0:a"] = threading.Event()
    with rig(f) as (_, runtime, _, _, _, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a"))
            assert f.events["step0:a"].wait(3)
            f.version = "v2"
            f.release()
            with pytest.raises(RuntimeError, match="weights_version changed"):
                future.result(timeout=3)
        assert [request.request_id for request in f.requests] == ["a:0"]
        assert len(runtime.last_rollout_turns[0][1]) == 1
        assert runtime.cleanup_report.closed


def test_running_batch_is_not_reentrant_and_invalid_inputs_do_not_create_environments():
    f = Fixture()
    f.turns = 1
    f.gates["generation:a:0"] = threading.Event()
    with rig(f) as (_, runtime, _, _, _, _):
        with pytest.raises(ValueError, match="unique"):
            runtime.run_batch(tasks("duplicate", "duplicate"))
        assert not f.log
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a"))
            try:
                assert f.events["generation:a:0"].wait(3)
                with pytest.raises(RuntimeError, match="active rollout batch"):
                    runtime.run_batch(tasks("other"))
                assert not f.events["create:other"].is_set()
                with pytest.raises(ValueError, match="Only an unacknowledged"):
                    runtime.reconcile_environment_cleanup(
                        Settlement("not-a-close", "cancelled", "unrelated proof")
                    )
            finally:
                f.release()
            assert len(future.result(timeout=3)) == 1
        # Completed runtime and borrowed dispatcher remain reusable.
        assert runtime.run_batch(tasks("next"))[0].task_id == "next"


def test_absolute_deadline_stops_waiting_without_lying_about_environment_settlement():
    f = Fixture()
    f.gates["step0:a"] = threading.Event()
    control = RunControl(timeout_s=1.0)
    with rig(f, control=control, cleanup_timeout=0.05) as (_, runtime, _, _, _, _):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
            future = callers.submit(runtime.run_batch, tasks("a"))
            try:
                assert f.events["step0:a"].wait(3)
                with pytest.raises(TimeoutError):
                    future.result(timeout=3)
                assert control.cleanup_unknown
                assert not f.events["close:a"].is_set()
                assert not f.events["generation:a:1"].is_set()
            finally:
                f.release()
            until(lambda: runtime.cleanup_report.closed)


def test_history_requires_legacy_mode_before_environment_or_generation():
    class Control(RunControl):
        def history_messages(self):
            return [{"role": "user", "content": "previous"}]

    with rig(control=Control()) as (f, runtime, _, _, _, _):
        with pytest.raises(ValueError, match="fresh trajectories"):
            runtime.run_batch(tasks("a"))
        assert not f.log


def test_init_failure_closes_created_environment_on_its_worker():
    f = Fixture()
    failure = RuntimeError("init failed")
    f.failures["init:a"] = failure
    with rig(f) as (_, runtime, _, _, _, _):
        with pytest.raises(RuntimeError) as caught:
            runtime.run_batch(tasks("a"))
        assert caught.value is failure
        assert not f.requests
        assert Counter(key for key, _ in f.log)["close:a"] == 1
        assert Counter(key for key, _ in f.log)["terminate:a"] == 0
        assert runtime.cleanup_report.closed


def test_verl_generation_uses_persistent_owner_loop_and_preserves_native_tokens():
    from alphacore.generation import VerlLLMServerGenerationBackend

    loops, caller_loops = set(), set()

    class Client:
        async def generate(self, **kwargs):
            loops.add(id(asyncio.get_running_loop()))
            await asyncio.sleep(0)
            return SimpleNamespace(token_ids=[20, 21], log_probs=[-0.2, -0.1], stop_reason="stop")

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [10, 11]

        def decode(self, ids):
            return "native answer"

    raw = VerlLLMServerGenerationBackend(
        Client(), Tokenizer(), model_name="model", tokenizer_id="fixture", weights_version="v1"
    )
    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    dispatcher = GenerationDispatcher(raw, owner=owner, resource="policy")
    f = Fixture()
    f.turns = 1
    runtime = AlphaApolloAgentRuntime(
        dispatcher.backend,
        model="model",
        environment_factory=lambda task: Environment(task, f),
        generation_dispatcher=dispatcher,
        scheduling=NativeSchedulingOptions("independent", 2),
        event_observer=lambda event: caller_loops.add(id(asyncio.get_running_loop())),
    )
    try:
        results = runtime.run_batch(tasks("a", "b")) + runtime.run_batch(tasks("c"))
        assert len(loops) == 1 and loops.isdisjoint(caller_loops)
        for result in results:
            response = result.turns[0].generation_response
            assert response.prompt_token_ids == (10, 11)
            assert response.response_token_ids == (20, 21)
            assert response.response_logprobs == (-0.2, -0.1)
            assert response.provenance.weights_version == "v1"
    finally:
        runtime.close(3)
        assert dispatcher.close(3).closed
        assert owner.close(3).closed


@pytest.mark.parametrize("bad", ["raw", "missing_dispatcher", "batch_environment", "projector"])
def test_independent_capability_mismatches_fail_before_work(bad):
    with rig() as (f, runtime, _, raw, _, _):
        dispatcher = runtime._generation_dispatcher
        backend = dispatcher.backend
        options = {
            "model": "model",
            "generation_dispatcher": dispatcher,
            "scheduling": NativeSchedulingOptions("independent", 2),
            "environment_factory": lambda task: Environment(task, f),
        }
        if bad == "raw":
            backend = raw
        elif bad == "missing_dispatcher":
            options["generation_dispatcher"] = None
        elif bad == "batch_environment":
            options.pop("environment_factory")
            options["environment_batch_factory"] = lambda tasks: None
        else:
            options["environment_projector"] = SimpleNamespace(
                project_response=lambda r: r, continuation_messages=lambda *a: ()
            )
        with pytest.raises((TypeError, ValueError)):
            AlphaApolloAgentRuntime(backend, **options)
        assert not f.log and not f.requests


def test_stop_while_final_close_is_blocked_retains_worker_until_release():
    from alphaapollo.tool_execution.control import StopRequested

    f = Fixture()
    f.turns = 1
    f.gates["close:a"] = threading.Event()
    control = RunControl()
    with rig(f, control=control, cleanup_timeout=0.05) as (_, runtime, *rest):
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(runtime.run_batch, tasks("a"))
            try:
                assert f.events["close:a"].wait(3)
                control.cancel()
                with pytest.raises(StopRequested) as stopped:
                    future.result(2)
                assert stopped.value.native_cleanup_report.unresolved_operation_ids
                assert f.live == 1
            finally:
                f.release()
            until(lambda: runtime.cleanup_report.closed)
            assert f.live == 0


def test_full_generation_queue_retries_only_the_unadmitted_request(monkeypatch):
    from alphacore.execution.concurrency import AdmissionQueueFull

    f = Fixture()
    f.turns = 1
    gate = threading.Event()
    f.gates = {f"generation:{name}:0": gate for name in "abc"}
    saturated = threading.Event()
    with rig(f, window=3, limit=1, pending=1) as (_, runtime, *rest):
        dispatcher = runtime._generation_dispatcher
        submit = dispatcher.submit

        def observing_submit(*args, **kwargs):
            try:
                return submit(*args, **kwargs)
            except AdmissionQueueFull:
                saturated.set()
                raise

        monkeypatch.setattr(dispatcher, "submit", observing_submit)
        with concurrent.futures.ThreadPoolExecutor(1) as caller:
            future = caller.submit(runtime.run_batch, tasks("a", "b", "c"))
            try:
                assert saturated.wait(3)
            finally:
                gate.set()
            assert [result.task_id for result in future.result(3)] == list("abc")
        assert sorted(r.request_id for r in f.requests) == ["a:0", "b:0", "c:0"]


def test_independent_episode_schemas_use_slot_worker_and_grants():
    from alphaapollo.tool_execution.tools import ToolSpec

    class EpisodeEnvironment(Environment):
        def tool_specs(self):
            self.touch("schemas")
            return [
                ToolSpec(name, self.task.task_id, {"type": "object"}) for name in ("echo", "extra")
            ]

    f = Fixture()
    f.turns = 1
    schemas = ({"type": "function", "function": {"name": "echo"}},)
    with rig(f, tools=schemas, environment_type=EpisodeEnvironment) as (_, runtime, *rest):
        runtime.run_batch(
            [
                AgentTask(
                    name,
                    "system",
                    name,
                    tools=("echo",),
                    metadata={"agent_tool_schemas_from_environment": True},
                )
                for name in ("a", "b")
            ]
        )
        for request in f.requests:
            (tool,) = request.tools
            assert tool["function"]["name"] == "echo"
            assert tool["function"]["description"] == request.request_id.split(":")[0]
