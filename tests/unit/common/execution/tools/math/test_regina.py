"""Contract, lifecycle, and real-engine tests for the bounded Regina adapter."""

from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.domains.math.tools import (
    REGINA_INSPECT_SPEC,
    REGINA_PROPOSE_OR_APPLY_SPEC,
    KnotState,
    ReginaProcessClient,
    ReginaProcessError,
    ReginaToolExecutor,
    _regina_worker,
    state_digest,
)
from alphaapollo.domains.math.tools import regina as regina_module
from alphaapollo.domains.math.tools.regina import ReginaProtocolError, validate_move
from alphaapollo.tool_execution.environments import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest, ToolResponse, ToolSpec


class FakeReginaClient:
    def __init__(self, result: Mapping[str, Any] | None = None) -> None:
        self.result = dict(result or {"schema_version": 1, "regina_version": "fake"})
        self.calls: list[tuple[dict[str, Any], float]] = []

    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]:
        self.calls.append((dict(payload), timeout_s))
        return self.result


class FailingReginaClient:
    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]:
        del payload, timeout_s
        raise ReginaProcessError("installation", "Regina is unavailable")


def _unknot_state() -> KnotState:
    return KnotState.build([], zero_crossing_components=1, component_count=1)


def _request(tool_id: str, arguments: dict[str, Any]) -> ToolRequest:
    return ToolRequest(call_id="regina-call", tool_id=tool_id, arguments=arguments)


def _response_payload(response: ToolResponse) -> dict[str, Any]:
    payload = json.loads(response.stdout)
    assert isinstance(payload, dict)
    return payload


def test_regina_specs_are_model_visible_and_catalogued_without_default_tools() -> None:
    executor = ReginaToolExecutor(client=FakeReginaClient())

    assert executor.allowed_tool_ids == {"regina_inspect", "regina_propose_or_apply"}
    assert executor.catalog.list_specs() == (REGINA_INSPECT_SPEC, REGINA_PROPOSE_OR_APPLY_SPEC)
    assert all(
        isinstance(spec, ToolSpec) and spec.model_visible for spec in executor.catalog.list_specs()
    )


def test_knot_state_round_trips_zero_crossing_components() -> None:
    state = _unknot_state()

    assert KnotState.from_mapping(state.to_dict()) == state
    assert state.digest == state_digest([], 1)
    assert state.to_dict() == {
        "pd": [],
        "zero_crossing_components": 1,
        "crossing_count": 0,
        "component_count": 1,
        "digest": state.digest,
    }


@pytest.mark.parametrize(
    "change, message",
    [
        ({"crossing_count": 1}, "must equal"),
        ({"component_count": 0}, "must be exactly 1"),
        ({"digest": "model-authored"}, "does not match"),
        ({"extra": 1}, "unknown fields"),
    ],
)
def test_knot_state_rejects_untrusted_metadata(change: dict[str, Any], message: str) -> None:
    value = _unknot_state().to_dict()
    value.update(change)

    with pytest.raises(ReginaProtocolError, match=message):
        KnotState.from_mapping(value)


def test_knot_state_rejects_invalid_pd_labels() -> None:
    pd = [[1, 2, 3, 4]]
    value = {
        "pd": pd,
        "zero_crossing_components": 0,
        "crossing_count": 1,
        "component_count": 1,
        "digest": state_digest(pd, 0),
    }

    with pytest.raises(ReginaProtocolError, match="every label appearing exactly twice"):
        KnotState.from_mapping(value)


@pytest.mark.parametrize(
    ("zero_crossing_components", "component_count", "message"),
    (
        (2, 1, "zero_crossing_components exceeds 1"),
        (0, 2, "component_count must be exactly 1"),
    ),
)
def test_knot_state_bounds_component_counts_before_regina_reconstruction(
    zero_crossing_components: int,
    component_count: int,
    message: str,
) -> None:
    value = {
        "pd": [],
        "zero_crossing_components": zero_crossing_components,
        "crossing_count": 0,
        "component_count": component_count,
        "digest": state_digest([], zero_crossing_components),
    }

    with pytest.raises(ReginaProtocolError, match=message):
        KnotState.from_mapping(value)


def test_knot_state_rejects_diagrams_above_the_observation_safe_bound() -> None:
    pd = [[2 * index + 1, 2 * index + 2, 2 * index + 2, 2 * index + 1] for index in range(17)]
    value = {
        "pd": pd,
        "zero_crossing_components": 0,
        "crossing_count": 17,
        "component_count": 1,
        "digest": state_digest(pd, 0),
    }

    with pytest.raises(ReginaProtocolError, match="exceeds 16 crossings"):
        KnotState.from_mapping(value)


@pytest.mark.parametrize(
    "move",
    [
        {"operation": "R1_REMOVE", "crossing_index": 3},
        {"operation": "R2_REMOVE", "crossing_index": 4},
        {"operation": "R3", "crossing_index": 2, "side": 1},
        {"operation": "R1_ADD", "arc_id": -1, "side": 0, "sign": -1},
        {
            "operation": "R2_ADD",
            "upper_arc_id": 0,
            "upper_side": 0,
            "lower_arc_id": 1,
            "lower_side": 1,
        },
    ],
)
def test_move_locators_are_explicit_and_state_local(move: dict[str, Any]) -> None:
    assert validate_move(move) == move


def test_integral_json_numbers_match_the_public_integer_schema() -> None:
    assert validate_move({"operation": "R3", "crossing_index": 2.0, "side": 1.0}) == {
        "operation": "R3",
        "crossing_index": 2,
        "side": 1,
    }


def test_move_schema_documents_each_discriminated_locator() -> None:
    description = REGINA_PROPOSE_OR_APPLY_SPEC.parameters["properties"]["move"]["description"]

    assert "R1_REMOVE/R2_REMOVE -> crossing_index" in description
    assert "R3 -> crossing_index + side" in description
    assert "R1_ADD -> arc_id + side + sign" in description
    assert "R2_ADD -> upper_arc_id" in description


def test_move_locator_rejects_irrelevant_or_incomplete_fields() -> None:
    with pytest.raises(ReginaProtocolError, match="unknown fields"):
        validate_move({"operation": "R1_REMOVE", "crossing_index": 0, "side": 1})
    with pytest.raises(ReginaProtocolError, match="missing required"):
        validate_move({"operation": "R3", "crossing_index": 0})


def test_inspect_uses_the_context_timeout_and_returns_structured_output() -> None:
    client = FakeReginaClient({"schema_version": 1, "diagnostics": {"pd_ambiguous": False}})
    executor = ReginaToolExecutor(client=client, timeout_s=10)
    request = _request("regina_inspect", {"state": _unknot_state().to_dict()})

    response = executor.execute(request, ExecutionContext(session_id="s", timeout_s=2.5))

    assert response.exit_code == 0
    assert _response_payload(response) == {
        "ok": True,
        "result": {"schema_version": 1, "diagnostics": {"pd_ambiguous": False}},
    }
    assert client.calls == [({"action": "inspect", "state": _unknot_state().to_dict()}, 2.5)]


def test_enumeration_passes_only_bounded_system_configuration() -> None:
    client = FakeReginaClient()
    executor = ReginaToolExecutor(
        client=client,
        max_candidates=8,
        max_temporary_crossing_increase=1,
    )
    request = _request(
        "regina_propose_or_apply",
        {
            "mode": "enumerate",
            "state": _unknot_state().to_dict(),
            "include_additions": True,
            "limit": 3.0,
        },
    )

    response = executor.execute(request, ExecutionContext(session_id="s"))

    assert response.exit_code == 0
    assert client.calls[0][0] == {
        "action": "enumerate",
        "state": _unknot_state().to_dict(),
        "include_additions": True,
        "limit": 3,
        "max_temporary_crossing_increase": 1,
    }


def test_apply_rejects_enumeration_only_arguments_before_starting_process() -> None:
    client = FakeReginaClient()
    executor = ReginaToolExecutor(client=client)
    request = _request(
        "regina_propose_or_apply",
        {
            "mode": "apply",
            "state": _unknot_state().to_dict(),
            "move": {"operation": "R1_ADD", "arc_id": -1, "side": 0, "sign": 1},
            "include_additions": True,
        },
    )

    response = executor.execute(request, ExecutionContext(session_id="s"))

    assert response.exit_code == 1
    assert _response_payload(response)["error"]["category"] == "validation"
    assert client.calls == []


def test_catalog_rejects_unknown_arguments_before_starting_process() -> None:
    client = FakeReginaClient()
    executor = ReginaToolExecutor(client=client)
    request = _request(
        "regina_inspect",
        {"state": _unknot_state().to_dict(), "python": "import os"},
    )

    response = executor.execute(request, ExecutionContext(session_id="s"))

    assert response.exit_code == 1
    assert _response_payload(response)["error"] == {
        "category": "validation",
        "code": "invalid_arguments",
        "message": "$.arguments.python is not allowed",
    }
    assert client.calls == []


def test_process_failures_are_actionable_tool_results() -> None:
    executor = ReginaToolExecutor(client=FailingReginaClient())
    request = _request("regina_inspect", {"state": _unknot_state().to_dict()})

    response = executor.execute(request, ExecutionContext(session_id="s"))

    assert response.exit_code == 1
    assert _response_payload(response) == {
        "ok": False,
        "error": {"category": "installation", "message": "Regina is unavailable"},
    }


def test_process_client_classifies_malformed_worker_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        regina_module,
        "_run_worker_process",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "not-json", ""),
    )

    with pytest.raises(ReginaProcessError, match="invalid JSON") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "parse"


def test_process_client_classifies_startup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_to_start(*args: object, **kwargs: object) -> object:
        raise OSError("interpreter unavailable")

    monkeypatch.setattr(subprocess, "Popen", fail_to_start)

    with pytest.raises(ReginaProcessError, match="could not start") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "startup"


def test_process_client_classifies_nonzero_unstructured_exit_as_execution_failure() -> None:
    executable = shutil.which("false")
    assert executable is not None

    with pytest.raises(ReginaProcessError, match="before returning a structured") as error:
        ReginaProcessClient(python_executable=executable).invoke(
            {"action": "inspect"},
            timeout_s=1,
        )

    assert error.value.category == "execution"


@pytest.mark.parametrize("timeout_s", [True, "1"])
def test_regina_timeouts_reject_booleans_and_non_numbers(timeout_s: object) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=timeout_s)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite and positive"):
        ReginaToolExecutor(client=FakeReginaClient(), timeout_s=timeout_s)  # type: ignore[arg-type]


def test_process_client_classifies_a_non_object_envelope_as_protocol_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        regina_module,
        "_run_worker_process",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "[]", ""),
    )

    with pytest.raises(ReginaProcessError, match="must be an object") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "protocol"


@pytest.mark.parametrize("category", ("installation", "validation", "execution"))
def test_process_client_preserves_typed_worker_failure_categories(
    monkeypatch: pytest.MonkeyPatch,
    category: str,
) -> None:
    envelope = json.dumps(
        {"ok": False, "error": {"category": category, "message": "bounded failure"}}
    )
    monkeypatch.setattr(
        regina_module,
        "_run_worker_process",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, envelope, ""),
    )

    with pytest.raises(ReginaProcessError, match="bounded failure") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == category


def test_process_client_enforces_request_and_response_byte_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def oversized_response(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        return subprocess.CompletedProcess(args, 0, "{}", "")

    monkeypatch.setattr(regina_module, "_run_worker_process", oversized_response)
    with pytest.raises(ReginaProcessError, match="request exceeds") as request_error:
        ReginaProcessClient(max_request_bytes=1).invoke({"action": "inspect"}, timeout_s=1)
    assert request_error.value.category == "validation"
    assert called is False

    with pytest.raises(ReginaProcessError, match="response exceeds") as response_error:
        ReginaProcessClient(max_response_bytes=1).invoke({"action": "inspect"}, timeout_s=1)
    assert response_error.value.category == "protocol"
    assert called is True


def test_process_client_preserves_the_timeout_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(*args: object, **kwargs: object) -> object:
        raise ReginaProcessError("timeout", "Regina subprocess timed out")

    monkeypatch.setattr(regina_module, "_run_worker_process", timeout)

    with pytest.raises(ReginaProcessError, match="timed out") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "timeout"


def _worker_main_result(
    monkeypatch: pytest.MonkeyPatch,
    *,
    import_failure: BaseException | None = None,
    operation_failure: BaseException | None = None,
) -> tuple[int, dict[str, Any]]:
    stdin = io.StringIO("{}")
    stdout = io.StringIO()

    def load_regina(name: str) -> object:
        assert name == "regina"
        if import_failure is not None:
            raise import_failure
        return object()

    monkeypatch.setattr(_regina_worker.sys, "stdin", stdin)
    monkeypatch.setattr(_regina_worker.sys, "stdout", stdout)
    monkeypatch.setattr(_regina_worker.importlib, "import_module", load_regina)
    if operation_failure is not None:

        def fail_operation(*args: object, **kwargs: object) -> object:
            raise operation_failure

        monkeypatch.setattr(_regina_worker, "handle_request", fail_operation)
    status = _regina_worker.main()
    return status, json.loads(stdout.getvalue())


@pytest.mark.parametrize(
    ("failure", "category", "message"),
    (
        (
            ModuleNotFoundError("No module named 'regina'", name="regina"),
            "installation",
            "math-regina",
        ),
        (
            ModuleNotFoundError("No module named 'regina_native'", name="regina_native"),
            "startup",
            "Python ABI",
        ),
        (ImportError("libregina.so missing"), "startup", "Python ABI"),
        (OSError("native loader initialization failed"), "startup", "Python ABI"),
        (RuntimeError("native module initialization failed"), "startup", "Python ABI"),
    ),
)
def test_worker_classifies_optional_import_failures_actionably(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
    category: str,
    message: str,
) -> None:
    status, envelope = _worker_main_result(monkeypatch, import_failure=failure)

    assert status == 1
    assert envelope["error"]["category"] == category
    assert message in envelope["error"]["message"]


def test_worker_keeps_post_import_operation_failures_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status, envelope = _worker_main_result(
        monkeypatch,
        operation_failure=RuntimeError("native operation failed"),
    )

    assert status == 1
    assert envelope["error"] == {
        "category": "execution",
        "message": "Regina operation failed",
    }


def test_process_client_classifies_a_missing_worker_module_as_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = (
        "Error while finding module specification for "
        f"'{regina_module._WORKER_MODULE}' "
        "(ModuleNotFoundError: No module named 'alphaapollo')"
    )
    monkeypatch.setattr(
        regina_module,
        "_run_worker_process",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, "", diagnostic),
    )

    with pytest.raises(ReginaProcessError, match="selected Python") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "startup"


def test_process_client_classifies_a_transitive_bootstrap_import_as_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = (
        "Traceback (most recent call last):\n"
        '  File "alphaapollo/domains/math/tools/_regina_worker.py", line 12\n'
        "    import pydantic\n"
        "ModuleNotFoundError: No module named 'pydantic'"
    )
    monkeypatch.setattr(
        regina_module,
        "_run_worker_process",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, "", diagnostic),
    )

    with pytest.raises(ReginaProcessError, match="selected Python") as error:
        ReginaProcessClient().invoke({"action": "inspect"}, timeout_s=1)

    assert error.value.category == "startup"


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(os.name != "posix", reason="process-group cleanup is a POSIX contract")
def test_process_timeout_kills_and_reaps_the_worker_subtree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "grandchild.pid"
    wrapper = tmp_path / "regina-python-wrapper"
    # The POSIX subtree fixture needs no Python imports or site initialization;
    # only its live process group is part of the timeout/cleanup contract.
    wrapper.write_text(
        f"#!/bin/sh\n/bin/sleep 60 &\nprintf '%s\\n' \"$!\" > {shlex.quote(str(pid_path))}\nwait\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    grandchild_pid: int | None = None
    real_popen = subprocess.Popen

    def start_ready_worker(argv, *args, **kwargs):
        nonlocal grandchild_pid
        if argv[0] != str(wrapper):
            return real_popen(argv, *args, **kwargs)
        # Execute the known interpreter, not the newly written fixture as an
        # executable. Script admission/startup is outside the process-group oracle.
        process = real_popen(["/bin/sh", *argv], *args, **kwargs)
        try:
            # Establish the live subtree before communicate starts its unchanged
            # timeout. Cold interpreter startup is fixture setup, not the oracle.
            deadline = time.monotonic() + 2
            while not pid_path.is_file() and process.poll() is None:
                assert time.monotonic() < deadline, "wrapper child did not become ready"
                time.sleep(0.01)
            assert pid_path.is_file(), "wrapper exited without spawning its child"
            grandchild_pid = int(pid_path.read_text(encoding="utf-8"))
            assert _process_exists(grandchild_pid)
            return process
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=2)
            raise

    monkeypatch.setattr(regina_module.subprocess, "Popen", start_ready_worker)
    try:
        with pytest.raises(ReginaProcessError, match="timed out") as error:
            ReginaProcessClient(python_executable=str(wrapper)).invoke(
                {"action": "inspect"},
                timeout_s=0.75,
            )
        assert error.value.category == "timeout"
        assert pid_path.is_file(), "wrapper did not spawn its child before timeout"
        grandchild_pid = int(pid_path.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 2
        while _process_exists(grandchild_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _process_exists(grandchild_pid)
    finally:
        if grandchild_pid is not None and _process_exists(grandchild_pid):
            os.kill(grandchild_pid, signal.SIGKILL)


def test_regina_result_is_a_non_terminal_normal_tool_observation() -> None:
    client = FakeReginaClient({"schema_version": 1, "diagnostics": {"pd_ambiguous": False}})
    executor = ReginaToolExecutor(client=client)
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(
            executor,
            max_tool_calls=2,
            allowed_tool_ids=executor.allowed_tool_ids,
        )
    )
    environment.init(session_id="regina-tool-loop", actor="solver")
    action = {
        "tool_calls": [
            {
                "id": "inspect-call",
                "type": "function",
                "function": {
                    "name": "regina_inspect",
                    "arguments": json.dumps({"state": _unknot_state().to_dict()}),
                },
            }
        ]
    }

    step = environment.step(action)

    assert step.done is False
    assert step.metadata["tool_request"]["tool_id"] == "regina_inspect"
    assert step.metadata["tool_response"]["exit_code"] == 0
    assert step.metadata["tool_record"]["tool_id"] == "regina_inspect"
    environment.close()


def test_oversized_regina_result_becomes_a_small_structured_observation_error() -> None:
    executor = ReginaToolExecutor(client=FakeReginaClient({"payload": "x" * 2_048}))
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(
            executor,
            max_tool_calls=1,
            allowed_tool_ids=executor.allowed_tool_ids,
        )
    )
    environment.init(session_id="regina-observation-bound", actor="solver")
    action = {
        "tool_calls": [
            {
                "id": "inspect-call",
                "type": "function",
                "function": {
                    "name": "regina_inspect",
                    "arguments": json.dumps({"state": _unknot_state().to_dict()}),
                },
            }
        ]
    }

    step = environment.step(action)

    response = json.loads(step.metadata["tool_response"]["stdout"])
    assert step.metadata["tool_response"]["exit_code"] == 1
    assert response["error"]["category"] == "observation"
    assert "retry enumeration with a smaller limit" in step.observation
    assert "stdout truncated" not in step.observation
    environment.close()


def test_closed_executor_refuses_new_calls() -> None:
    executor = ReginaToolExecutor(client=FakeReginaClient())
    executor.close()

    with pytest.raises(RuntimeError, match="closed"):
        executor.execute(
            _request("regina_inspect", {"state": _unknot_state().to_dict()}),
            ExecutionContext(session_id="s"),
        )


def test_real_regina_digests_the_complete_request_and_state_separately() -> None:
    regina = pytest.importorskip("regina", reason="requires the optional math-regina extra")
    link = regina.ExampleLink.trefoil()
    state = KnotState.build(
        [list(crossing) for crossing in link.pdData()],
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )
    client = ReginaProcessClient()

    inspected = client.invoke({"action": "inspect", "state": state.to_dict()}, timeout_s=30)
    enumerated = client.invoke(
        {
            "action": "enumerate",
            "state": state.to_dict(),
            "include_additions": False,
            "limit": 1,
            "max_temporary_crossing_increase": 2,
        },
        timeout_s=30,
    )

    assert inspected["state"]["digest"] == state.digest
    assert enumerated["state"]["digest"] == state.digest
    assert inspected["input_digest"] != enumerated["input_digest"]
    assert inspected["output_digest"].startswith("sha256:")
    assert enumerated["output_digest"].startswith("sha256:")


def test_real_regina_monster_sequence_is_replayable_through_subprocess() -> None:
    regina = pytest.importorskip("regina", reason="requires the optional math-regina extra")
    link = regina.ExampleLink.monster()
    state = KnotState.build(
        [list(crossing) for crossing in link.pdData()],
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )
    executor = ReginaToolExecutor(client=ReginaProcessClient(), timeout_s=30)
    context = ExecutionContext(session_id="real-regina", timeout_s=30)
    moves = (
        {"operation": "R3", "crossing_index": 3, "side": 0},
        {"operation": "R2_REMOVE", "crossing_index": 7},
        {"operation": "R3", "crossing_index": 3, "side": 1},
        {"operation": "R2_REMOVE", "crossing_index": 5},
        {"operation": "R3", "crossing_index": 0, "side": 0},
        {"operation": "R1_REMOVE", "crossing_index": 3},
        {"operation": "R2_REMOVE", "crossing_index": 2},
        {"operation": "R2_REMOVE", "crossing_index": 0},
        {"operation": "R1_REMOVE", "crossing_index": 0},
    )

    rotated_pd = [*state.to_dict()["pd"][1:], state.to_dict()["pd"][0]]
    noncanonical = KnotState.build(
        rotated_pd,
        zero_crossing_components=0,
        component_count=1,
    )
    inspection = executor.execute(
        _request("regina_inspect", {"state": noncanonical.to_dict()}),
        context,
    )
    assert inspection.exit_code == 0, inspection.stdout
    assert _response_payload(inspection)["result"]["state"] == noncanonical.to_dict()

    rotated_enumeration = executor.execute(
        _request(
            "regina_propose_or_apply",
            {"mode": "enumerate", "state": noncanonical.to_dict(), "limit": 10},
        ),
        context,
    )
    assert rotated_enumeration.exit_code == 0, rotated_enumeration.stdout
    rotated_result = _response_payload(rotated_enumeration)["result"]
    assert rotated_result["state"] == noncanonical.to_dict()
    rotated_move = next(move for move in rotated_result["moves"] if move["operation"] == "R3")
    rotated_apply = executor.execute(
        _request(
            "regina_propose_or_apply",
            {"mode": "apply", "state": rotated_result["state"], "move": rotated_move},
        ),
        context,
    )
    assert rotated_apply.exit_code == 0, rotated_apply.stdout

    enumeration = executor.execute(
        _request(
            "regina_propose_or_apply",
            {"mode": "enumerate", "state": state.to_dict(), "limit": 10},
        ),
        context,
    )
    assert enumeration.exit_code == 0, enumeration.stdout
    assert {"operation": "R3", "crossing_index": 3, "side": 0} in _response_payload(enumeration)[
        "result"
    ]["moves"]

    oversized_enumeration = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "enumerate",
                "state": state.to_dict(),
                "include_additions": True,
                "limit": 10,
            },
        ),
        context,
    )
    assert oversized_enumeration.exit_code == 1
    assert _response_payload(oversized_enumeration)["error"]["category"] == "observation"

    mixed_enumeration = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "enumerate",
                "state": state.to_dict(),
                "include_additions": True,
                "limit": 5,
            },
        ),
        context,
    )
    assert mixed_enumeration.exit_code == 0, mixed_enumeration.stdout
    operations = {
        move["operation"] for move in _response_payload(mixed_enumeration)["result"]["moves"]
    }
    assert {"R1_ADD", "R2_ADD"} <= operations

    crossing_counts = [state.crossing_count]
    for index, move in enumerate(moves):
        response = executor.execute(
            _request(
                "regina_propose_or_apply",
                {"mode": "apply", "state": state.to_dict(), "move": move},
            ),
            context,
        )
        assert response.exit_code == 0, response.stdout
        assert len(response.stdout.encode("utf-8")) <= 1024
        result = _response_payload(response)["result"]
        assert "before_state" not in result
        assert "after_diagnostics" not in result
        assert result["receipt"]["before_digest"] == state.digest
        state = KnotState.from_mapping(result["after_state"])
        if index in (1, 3, 5, 6, 7, 8):
            crossing_counts.append(state.crossing_count)

    assert crossing_counts == [10, 8, 6, 5, 3, 1, 0]
    assert state.zero_crossing_components == 1
    assert state.component_count == 1

    additions = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "enumerate",
                "state": state.to_dict(),
                "include_additions": True,
                "limit": 4,
            },
        ),
        context,
    )
    addition_moves = _response_payload(additions)["result"]["moves"]
    assert addition_moves[0]["operation"] == "R1_ADD"


def test_real_regina_applies_a_bounded_r2_addition() -> None:
    regina = pytest.importorskip("regina", reason="requires the optional math-regina extra")
    link = regina.ExampleLink.trefoil()
    state = KnotState.build(
        [list(crossing) for crossing in link.pdData()],
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )
    executor = ReginaToolExecutor(client=ReginaProcessClient(), timeout_s=30)
    response = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "apply",
                "state": state.to_dict(),
                "move": {
                    "operation": "R2_ADD",
                    "upper_arc_id": 0,
                    "upper_side": 0,
                    "lower_arc_id": 2,
                    "lower_side": 0,
                },
            },
        ),
        ExecutionContext(session_id="real-regina-r2", timeout_s=30),
    )

    assert response.exit_code == 0, response.stdout
    result = _response_payload(response)["result"]
    assert result["receipt"]["crossing_delta"] == 2
    assert result["after_state"]["crossing_count"] == 5


def test_real_regina_never_enumerates_additions_past_the_absolute_state_bound() -> None:
    regina = pytest.importorskip("regina", reason="requires the optional math-regina extra")
    link = regina.ExampleLink.trefoil()
    state = KnotState.build(
        [list(crossing) for crossing in link.pdData()],
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )
    executor = ReginaToolExecutor(client=ReginaProcessClient(), timeout_s=30)
    context = ExecutionContext(session_id="real-regina-absolute-bound", timeout_s=30)

    while state.crossing_count < 15:
        enumeration = executor.execute(
            _request(
                "regina_propose_or_apply",
                {
                    "mode": "enumerate",
                    "state": state.to_dict(),
                    "include_additions": True,
                    "limit": 5,
                },
            ),
            context,
        )
        assert enumeration.exit_code == 0, enumeration.stdout
        move = next(
            item
            for item in _response_payload(enumeration)["result"]["moves"]
            if item["operation"] == "R1_ADD"
        )
        applied = executor.execute(
            _request(
                "regina_propose_or_apply",
                {"mode": "apply", "state": state.to_dict(), "move": move},
            ),
            context,
        )
        assert applied.exit_code == 0, applied.stdout
        state = KnotState.from_mapping(_response_payload(applied)["result"]["after_state"])

    at_fifteen = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "enumerate",
                "state": state.to_dict(),
                "include_additions": True,
                "limit": 5,
            },
        ),
        context,
    )
    moves = _response_payload(at_fifteen)["result"]["moves"]
    assert any(move["operation"] == "R1_ADD" for move in moves)
    assert all(move["operation"] != "R2_ADD" for move in moves)
    r1_add = next(move for move in moves if move["operation"] == "R1_ADD")
    applied = executor.execute(
        _request(
            "regina_propose_or_apply",
            {"mode": "apply", "state": state.to_dict(), "move": r1_add},
        ),
        context,
    )
    assert applied.exit_code == 0, applied.stdout
    state = KnotState.from_mapping(_response_payload(applied)["result"]["after_state"])
    assert state.crossing_count == 16

    at_sixteen = executor.execute(
        _request(
            "regina_propose_or_apply",
            {
                "mode": "enumerate",
                "state": state.to_dict(),
                "include_additions": True,
                "limit": 5,
            },
        ),
        context,
    )
    assert all(
        move["operation"] not in {"R1_ADD", "R2_ADD"}
        for move in _response_payload(at_sixteen)["result"]["moves"]
    )
