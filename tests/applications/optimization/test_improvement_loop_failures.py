"""Faults cross the real HTTP, history, journal and installed-package boundaries."""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from alphahebe.runs import RunRepository

from scripts import check_improvement_loop

_CHILD = r"""
import importlib.util
import json
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

script, output, endpoint, fault, resume = sys.argv[1:]
spec = importlib.util.spec_from_file_location('loop_acceptance', script)
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)

# The short socket deadline is identical on first execution and resume.
original_mapping = loop._run_mapping
def mapping(*args):
    result = original_mapping(*args)
    result['runtimes']['solver']['options']['backend']['options']['timeout'] = 0.2
    return result
loop._run_mapping = mapping

if fault == 'invalid_candidate':
    original_propose = loop._RecordedMethod.propose
    def propose(self, incumbent):
        proposal = original_propose(self, incumbent)
        return replace(proposal, patch=replace(proposal.patch, before_digest='0' * 64))
    loop._RecordedMethod.propose = propose
elif fault == 'judge_failure':
    original_score = loop._Scoring.score
    def score(self, result):
        if result.input_id.startswith('holdout-'):
            raise RuntimeError('injected judge unavailable')
        return original_score(self, result)
    loop._Scoring.score = score
elif fault in {'crash_after_evidence', 'cancel_after_evidence'}:
    original_complete = loop.SearchJournal._complete_call
    def complete(self, record, result):
        if (self.path.name == 'promotion-calls.json'
            and record['request'].get('candidate_id') == 'candidate'):
            if fault == 'crash_after_evidence':
                os._exit(73)
            if fault == 'cancel_after_evidence':
                os.kill(os.getpid(), signal.SIGINT)
        return original_complete(self, record, result)
    loop.SearchJournal._complete_call = complete
elif fault == 'disk_after_evidence':
    import alphahebe._internal.json_file as json_file
    original_replace = json_file.os.replace
    def replace_file(source, destination, **kwargs):
        if Path(destination).name == 'promotion-calls.json':
            state = json.loads(Path(source).read_text())['state']
            if any(call.get('status') == 'complete'
                   and call['request'].get('candidate_id') == 'candidate'
                   for call in state['calls']):
                raise OSError(28, 'injected journal disk full')
        return original_replace(source, destination, **kwargs)
    json_file.os.replace = replace_file
elif fault == 'disk_final_summary':
    original_atomic = loop.atomic_json
    def atomic(path, value):
        if path.name == 'acceptance.json':
            raise OSError(28, 'injected summary disk full')
        return original_atomic(path, value)
    loop.atomic_json = atomic

result = loop.check_loop(
    Path(output), endpoint, 'task-fixture', reflection_model='reflection-fixture',
    model_identity={'provider': 'fault-http-fixture-v1'}, resume=resume == '1',
)
print(json.dumps(result))
"""


class _Endpoint:
    def __init__(self):
        self.requests = []
        self.fault = None
        self.entered = threading.Event()
        self.release = threading.Event()

    def answer(self, request):
        if request["model"] == "reflection-fixture":
            return (
                "<IMPROVED_VARIABLE>Add the operands. Return only the integer.</IMPROVED_VARIABLE>"
            )
        system = " ".join(m["content"] for m in request["messages"] if m["role"] == "system")
        problem = " ".join(m["content"] for m in request["messages"] if m["role"] == "user")
        operands = re.search(r"Compute (\d+) \+ (\d+)\.", problem)
        assert operands is not None
        return str(sum(map(int, operands.groups()))) if "Add the operands" in system else "0"

    @staticmethod
    def is_candidate_holdout(request):
        messages = json.dumps(request["messages"])
        return "Add the operands" in messages and "Compute 9 + 6." in messages


@pytest.fixture
def endpoint():
    state = _Endpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(request)
            fault_target = (
                request["model"] == "reflection-fixture"
                if state.fault == "pause"
                else state.is_candidate_holdout(request)
            )
            if state.fault and fault_target:
                state.entered.set()
                if state.fault == "disconnect":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                if state.fault in {"timeout", "pause"}:
                    state.release.wait(timeout=10)
                    if state.fault == "timeout":
                        return
            body = json.dumps(
                {
                    "id": f"fault-fixture-{len(state.requests)}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": (
                                "length"
                                if state.fault == "reflection_truncated"
                                and request["model"] == "reflection-fixture"
                                else "stop"
                            ),
                            "message": {"role": "assistant", "content": state.answer(request)},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def _command(output, endpoint, fault="none", *, resume=False):
    return [
        sys.executable,
        "-I",
        "-c",
        _CHILD,
        str(Path(check_improvement_loop.__file__).resolve()),
        str(output),
        endpoint.url,
        fault,
        "1" if resume else "0",
    ]


def _run(output, endpoint, fault="none", *, resume=False):
    return subprocess.run(
        _command(output, endpoint, fault, resume=resume),
        cwd=output.parent,
        capture_output=True,
        text=True,
        timeout=45,
    )


def _repository(output):
    return RunRepository(output / "history", protected_access_token="local-acceptance")


def _assert_baseline_retained(output):
    repository = _repository(output)
    versions = repository.list_versions("local-loop")
    baseline = next(version for version in versions if not version.parent_version_ids)
    assert repository.current_version("local-loop") == baseline.version_id
    assert not (output / "acceptance.json").exists()
    assert not (output / "next-execution").exists()
    return repository


@pytest.mark.parametrize("fault", ["timeout", "disconnect"])
def test_transport_failure_cannot_promote_or_repeat_pending_dispatch(tmp_path, endpoint, fault):
    output = tmp_path / "run"
    endpoint.fault = fault
    first = _run(output, endpoint)
    assert first.returncode != 0, first.stdout + first.stderr
    assert endpoint.entered.is_set()
    repository = _assert_baseline_retained(output)
    executions = repository.list_executions("local-loop")
    assert len(executions) == 2
    failed = next(e for e in executions if e.envelope["candidate_id"] == "candidate")
    assert failed.status == "failed"
    assert failed.error
    count = len(endpoint.requests)
    endpoint.fault = None
    endpoint.release.set()
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode != 0
    journal = json.loads((output / "promotion-calls.json").read_text())["state"]
    assert journal["calls"][-1]["status"] == "pending"
    assert len(endpoint.requests) == count
    assert len(repository.list_executions("local-loop")) == 2
    _assert_baseline_retained(output)


def test_invalid_materialized_candidate_is_recorded_before_promotion(tmp_path, endpoint):
    output = tmp_path / "run"
    first = _run(output, endpoint, "invalid_candidate")
    assert first.returncode != 0
    assert "stale" in first.stderr
    repository = _assert_baseline_retained(output)
    assert len(repository.list_versions("local-loop")) == 1
    assert not repository.list_executions("local-loop")
    attempts = repository.list_attempts("local-loop")
    assert any(attempt.rejection_reason == "materialization_failed" for attempt in attempts)
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, "invalid_candidate", resume=True)
    assert repeated.returncode != 0
    assert "stale" in repeated.stderr
    assert len(endpoint.requests) == count


def test_judge_failure_retains_failed_execution_and_refuses_reexecution(tmp_path, endpoint):
    output = tmp_path / "run"
    first = _run(output, endpoint, "judge_failure")
    assert first.returncode != 0
    repository = _assert_baseline_retained(output)
    executions = repository.list_executions("local-loop")
    assert executions
    assert all(execution.status == "failed" for execution in executions)
    assert any("judge unavailable" in execution.error for execution in executions)
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode != 0
    assert len(endpoint.requests) == count
    _assert_baseline_retained(output)


def test_truncated_reflection_never_authorizes_a_candidate(tmp_path, endpoint):
    output = tmp_path / "run"
    endpoint.fault = "reflection_truncated"
    first = _run(output, endpoint)
    assert first.returncode != 0
    repository = _assert_baseline_retained(output)
    assert len(repository.list_versions("local-loop")) == 1
    assert not repository.list_executions("local-loop")
    assert any(
        a.rejection_reason == "method_failed" for a in repository.list_attempts("local-loop")
    )
    for task in check_improvement_loop.HOLDOUT:
        assert task.problem not in json.dumps(endpoint.requests)
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode != 0
    assert len(endpoint.requests) == count


@pytest.mark.parametrize("fault", ["crash_after_evidence", "cancel_after_evidence"])
def test_terminal_receipt_recovers_process_crash_or_cancellation_without_reexecution(
    tmp_path, endpoint, fault
):
    output = tmp_path / "run"
    first = _run(output, endpoint, fault)
    assert first.returncode != 0
    repository = _assert_baseline_retained(output)
    assert len(repository.list_executions("local-loop")) == 2
    assert all(e.status == "complete" for e in repository.list_executions("local-loop"))
    assert len(list((output / "promotion-calls-receipts").glob("*.json"))) == 2
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    # Only the explicit subsequent task has not run before the interruption.
    assert len(endpoint.requests) == count + 1
    assert "Compute 11 + 12." in json.dumps(endpoint.requests[-1])
    result = json.loads((output / "acceptance.json").read_text())
    assert result["reason"] == "higher_promotion_score"
    assert result["next_execution"]["final_answer"] == "23"
    assert len(repository.list_executions("local-loop")) == 2
    assert len(repository.list_selections("local-loop")) == 1


def test_final_summary_disk_failure_recovers_without_repeating_any_call(tmp_path, endpoint):
    output = tmp_path / "run"
    first = _run(output, endpoint, "disk_final_summary")
    assert first.returncode != 0
    assert "summary disk full" in first.stderr
    assert not (output / "acceptance.json").exists()
    repository = _repository(output)
    assert len(repository.list_selections("local-loop")) == 1
    trajectory = (output / "next-execution" / "trajectories.jsonl").read_bytes()
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert len(endpoint.requests) == count
    assert (output / "next-execution" / "trajectories.jsonl").read_bytes() == trajectory
    assert len(repository.list_selections("local-loop")) == 1


def test_concurrent_dispatch_refused_while_run_lock_is_owned(tmp_path, endpoint):
    output = tmp_path / "run"
    endpoint.fault = "pause"
    first = subprocess.Popen(
        _command(output, endpoint),
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert endpoint.entered.wait(timeout=30)
        count = len(endpoint.requests)
        duplicate = _run(output, endpoint, resume=True)
        assert duplicate.returncode != 0
        assert "BlockingIOError" in duplicate.stderr
        assert len(endpoint.requests) == count
    finally:
        endpoint.release.set()
        try:
            stdout, stderr = first.communicate(timeout=45)
        except subprocess.TimeoutExpired:
            first.kill()
            first.communicate(timeout=5)
            raise
    assert first.returncode == 0, stdout + stderr


def test_promotion_journal_disk_failure_reconciles_durable_evidence(tmp_path, endpoint):
    output = tmp_path / "run"
    first = _run(output, endpoint, "disk_after_evidence")
    assert first.returncode != 0
    assert "RunPersistenceError" in first.stderr, first.stdout + first.stderr
    assert "injected journal disk full" in first.stderr
    repository = _repository(output)
    assert len(repository.list_executions("local-loop")) == 2
    assert all(e.status == "complete" for e in repository.list_executions("local-loop"))
    count = len(endpoint.requests)
    repeated = _run(output, endpoint, resume=True)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert len(endpoint.requests) == count + 1
    assert len(repository.list_executions("local-loop")) == 2
    assert len(repository.list_selections("local-loop")) == 1


@pytest.mark.parametrize("retain_execution_directory", [True, False])
def test_missing_next_journal_refuses_reexecution_of_an_accepted_run(
    tmp_path, endpoint, retain_execution_directory
):
    output = tmp_path / "run"
    first = _run(output, endpoint)
    assert first.returncode == 0, first.stdout + first.stderr
    repository = _repository(output)
    accepted = (output / "acceptance.json").read_bytes()
    executions = repository.list_executions("local-loop")
    selections = repository.list_selections("local-loop")
    count = len(endpoint.requests)
    (output / "next-calls.json").unlink()
    if not retain_execution_directory:
        shutil.move(output / "next-execution", tmp_path / "retained-next-execution")

    repeated = _run(output, endpoint, resume=True)

    assert repeated.returncode != 0
    assert "without its dispatch journal" in repeated.stderr
    assert len(endpoint.requests) == count
    assert (output / "acceptance.json").read_bytes() == accepted
    assert repository.list_executions("local-loop") == executions
    assert repository.list_selections("local-loop") == selections
    assert not (output / "next-calls.json").exists()
