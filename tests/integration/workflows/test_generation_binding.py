import concurrent.futures
import json
import threading
import time

import pytest
from alphacore.execution.concurrency import ResourceLimits, ResourceOwner

from alphaapollo.execution import execute_problem
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.tool_execution.control import RunControl, StopRequested
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.generation_binding import WorkflowGenerationBinding
from alphaapollo.workflows.setup.composition import compose_resources

from .test_main import _run_mapping, _solver_then_verifier


def config(path, *, openai=False):
    raw = _run_mapping(path)
    if openai:
        raw["runtimes"]["solver"]["options"]["backend"] = {
            "type": "openai_compatible",
            "options": {"base_url": "http://example.invalid/v1", "max_retries": 0},
        }
    return parse_run_config(raw, base_dir=path)


def task(name):
    return AgentTask(name, "You are helpful.", "Answer publicly.")


def test_public_execution_uses_binding_and_persists_resource_evidence(tmp_path):
    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    binding = WorkflowGenerationBinding(owner, {"solver": "policy"})
    try:
        result = execute_problem(
            config(tmp_path),
            task_id="one",
            problem="A public task",
            output_dir=tmp_path / "run",
            generation_binding=binding,
        )
        assert result.model_calls == 1
        evidence = json.loads(result.trajectory_path.read_text(encoding="utf-8"))
        assert '"generation_dispatch"' in json.dumps(evidence)
        assert '"policy"' in json.dumps(evidence)
        # Composition borrowed this owner and did not shut it down.
        assert owner.snapshot()[0].running_operation_ids == ()
        with compose_resources(
            config(tmp_path / "second"), generation_binding=binding
        ) as resources:
            assert resources.runtimes["solver"].run(task("second")).final_text
    finally:
        assert owner.close(3).closed


@pytest.mark.parametrize("bad", ["coverage", "retry", "transient_retry", "resource", "type"])
def test_binding_rejected_before_backend_construction(tmp_path, monkeypatch, bad):
    import alphaapollo.workflows.setup.runtime as runtime

    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    called = []
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **k: called.append(True))
    cfg = config(tmp_path, openai=True)
    try:
        if bad == "resource":
            with pytest.raises(ConfigError, match="Unknown resource"):
                WorkflowGenerationBinding(owner, {"solver": "missing"})
            return
        if bad in {"retry", "transient_retry"}:
            raw = _run_mapping(tmp_path)
            raw["runtimes"]["solver"]["options"]["backend"] = {
                "type": "openai_compatible",
                "options": {"base_url": "http://example.invalid"},
            }
            if bad == "transient_retry":
                raw["runtimes"]["solver"]["options"]["backend"]["options"].update(
                    max_retries=0, transient_retries=2
                )
            cfg = parse_run_config(raw, base_dir=tmp_path)
        binding = (
            object()
            if bad == "type"
            else WorkflowGenerationBinding(
                owner, {"other" if bad == "coverage" else "solver": "policy"}
            )
        )
        with pytest.raises(ConfigError):
            compose_resources(cfg, generation_binding=binding)
        assert not called
    finally:
        assert owner.close(3).closed


def test_bound_compositions_share_admission_without_cancelling_each_other(tmp_path, monkeypatch):
    from alphacore.generation.base import (
        BackendCapabilities,
        GenerationBackend,
        GenerationDispatchCapabilities,
        GenerationResponse,
    )

    import alphaapollo.workflows.setup.runtime as runtime

    lock = threading.Lock()
    started, release = threading.Event(), threading.Event()
    active = 0
    peak = 0

    class LocalBackend(GenerationBackend):
        @property
        def capabilities(self):
            return BackendCapabilities(False, False, False, "local_engine")

        @property
        def dispatch_capabilities(self):
            return GenerationDispatchCapabilities("thread", 2, remote=False)

        def _generate_batch(self, requests):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                started.set()
            try:
                assert release.wait(4)
                return [
                    GenerationResponse(r.request_id, "answer", r.group_id, r.sample_id)
                    for r in requests
                ]
            finally:
                with lock:
                    active -= 1

    monkeypatch.setattr(
        runtime, "_canonical_openai_backend_type", lambda: lambda **k: LocalBackend()
    )
    owner = ResourceOwner({"policy": ResourceLimits(1, 8)})
    binding = WorkflowGenerationBinding(owner, {"solver": "policy"})
    control = RunControl()
    first = compose_resources(
        config(tmp_path / "a", openai=True),
        generation_binding=binding,
        execution_control=control,
    )
    second = compose_resources(config(tmp_path / "b", openai=True), generation_binding=binding)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as callers:
        try:
            a = callers.submit(first.runtimes["solver"].run, task("a"))
            assert started.wait(2)
            b = callers.submit(second.runtimes["solver"].run, task("b"))
            deadline = time.monotonic() + 3
            while not owner.snapshot()[0].pending_operation_ids:
                assert time.monotonic() < deadline
                time.sleep(0.001)
            control.cancel()
            with pytest.raises(StopRequested):
                a.result(timeout=3)
            assert not b.done()
            release.set()
            assert b.result(timeout=3).final_text == "answer"
            assert peak == 1
        finally:
            release.set()
            first.close()
            second.close()
            assert owner.close(3).closed


def test_unbound_composition_keeps_legacy_fake_backend(tmp_path):
    with compose_resources(config(tmp_path)) as resources:
        result = resources.runtimes["solver"].run(task("legacy"))
        assert result.final_text
        assert "generation_dispatch" not in result.turns[0].generation_response.backend_metadata


def test_binding_also_covers_agent_verifier_runtime(tmp_path):
    raw = _run_mapping(tmp_path)
    role = _solver_then_verifier(raw)
    role.update(target="judge", input_template="{problem}\n{candidate}", output_format="json")
    raw["runtimes"]["judge_runtime"] = raw["runtimes"]["solver"]
    raw["verifiers"] = {"judge": {"type": "agent", "options": {"runtime": "judge_runtime"}}}
    cfg = parse_run_config(raw, base_dir=tmp_path)
    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    try:
        with pytest.raises(ConfigError, match="exactly the referenced"):
            compose_resources(
                cfg, generation_binding=WorkflowGenerationBinding(owner, {"solver": "policy"})
            )
        with compose_resources(
            cfg,
            generation_binding=WorkflowGenerationBinding(
                owner, {"solver": "policy", "judge_runtime": "policy"}
            ),
        ) as resources:
            response = resources.runtimes["judge_runtime"].run(task("judge"))
            assert (
                response.turns[0].generation_response.backend_metadata["generation_dispatch"][
                    "resource"
                ]
                == "policy"
            )
    finally:
        assert owner.close(3).closed


@pytest.mark.parametrize("independent", [False, True])
def test_unknown_remote_generation_is_retained_and_reported_by_apollo(
    tmp_path, monkeypatch, independent
):
    from alphacore.execution.concurrency import Settlement
    from alphacore.generation import (
        BackendCapabilities,
        GenerationBackend,
        GenerationCleanupError,
        GenerationDispatchCapabilities,
    )

    import alphaapollo.workflows.setup.runtime as runtime
    from alphaapollo.native_runtime import NativeCleanupError, NativeSchedulingOptions

    failure = TimeoutError("opaque provider timeout")
    closed = threading.Event()

    class RemoteBackend(GenerationBackend):
        @property
        def capabilities(self):
            return BackendCapabilities(False, False, False, "remote_engine")

        @property
        def dispatch_capabilities(self):
            return GenerationDispatchCapabilities("thread", remote=True)

        def _generate_batch(self, requests):
            raise failure

        def close(self):
            closed.set()

    monkeypatch.setattr(
        runtime, "_canonical_openai_backend_type", lambda: lambda **k: RemoteBackend()
    )
    owner = ResourceOwner({"policy": ResourceLimits(1, 2)})
    control = RunControl()
    resources = compose_resources(
        config(tmp_path, openai=True),
        generation_binding=WorkflowGenerationBinding(
            owner,
            {"solver": "policy"},
            scheduling=(
                {"solver": NativeSchedulingOptions("independent", 1, cleanup_timeout_s=0.05)}
                if independent
                else {}
            ),
        ),
        execution_control=control,
    )
    try:
        with pytest.raises(TimeoutError) as caught:
            resources.runtimes["solver"].run(task("unknown"))
        assert caught.value is failure
        deadline = time.monotonic() + 3
        while not owner.snapshot()[0].unknown_operation_ids:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        operation_id = owner.snapshot()[0].unknown_operation_ids[0]
        with pytest.raises(NativeCleanupError if independent else GenerationCleanupError):
            resources.close()
        assert control.cleanup_unknown == [operation_id]
        assert not closed.is_set()
        assert owner.snapshot()[0].running_operation_ids == (operation_id,)
        owner.reconcile(Settlement(operation_id, "failed", "fixture confirmed provider stopped"))
        assert closed.wait(3)
    finally:
        # This constructed backend has no actual remote service. Reconcile any
        # retained fixture work if an assertion failed, so no test owner leaks.
        for operation_id in owner.snapshot()[0].unknown_operation_ids:
            owner.reconcile(Settlement(operation_id, "failed", "fixture ended"))
        resources.close()
        assert owner.close(3).closed


def test_independent_binding_runs_through_public_execution_and_composition(tmp_path):
    from alphaapollo.native_runtime import NativeSchedulingOptions

    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    binding = WorkflowGenerationBinding(
        owner,
        {"solver": "policy"},
        scheduling={"solver": NativeSchedulingOptions("independent", 2)},
    )
    try:
        result = execute_problem(
            config(tmp_path),
            task_id="public-independent",
            problem="A public problem",
            output_dir=tmp_path / "independent-run",
            generation_binding=binding,
        )
        assert result.model_calls == 1
        assert '"native_scheduling"' in result.trajectory_path.read_text()
        with compose_resources(config(tmp_path), generation_binding=binding) as resources:
            runtime = resources.runtimes["solver"]
            results = runtime.run_batch([task("one"), task("two")])
            assert [r.task_id for r in results] == ["one", "two"]
            assert all(r.metadata["native_scheduling"]["mode"] == "independent" for r in results)
            assert runtime.cleanup_report.closed
    finally:
        assert owner.close(3).closed


def test_independent_binding_policy_is_checked_before_composition(tmp_path):
    from alphaapollo.native_runtime import NativeSchedulingOptions

    owner = ResourceOwner({"policy": ResourceLimits(2, 8)})
    try:
        with pytest.raises(ConfigError, match="scheduling must name bound runtimes"):
            WorkflowGenerationBinding(
                owner,
                {"solver": "policy"},
                scheduling={"missing": NativeSchedulingOptions("independent", 2)},
            )
    finally:
        assert owner.close(3).closed
