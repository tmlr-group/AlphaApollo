"""Real Environment/socket transitions with an in-process scientific backend double."""

import hashlib
import json

import pytest

from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)
from alphaapollo.tool_execution import ArtifactStore
from examples.bio.tool_bundle_runtime import build_bundle_environment
from tests.integration.examples.bio.test_tool_bundle_config import config_payload, resolve
from tests.unit.common.execution.tools.bio.test_retrieval import (
    _Manager,
    _payload,
    _RetrievalBackend,
)


def setup_environment(tmp_path, *, limit=2, payload=None):
    payload = _payload() if payload is None else payload
    (tmp_path / "snapshot.jsonl").write_bytes(payload)
    raw = config_payload()
    raw["candidate_ids"] = ["PERT_A", "PERT_B"]
    raw["max_tool_calls"] = limit
    raw["retrieval"]["snapshot"] = {
        "path": "snapshot.jsonl",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    raw["retrieval"]["record_count"] = len(payload.splitlines())
    backend = _RetrievalBackend()
    env = build_bundle_environment(
        resolve(raw),
        config_dir=tmp_path,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        manager=_Manager(backend),
    )
    env.init(session_id="bundle-session", actor="scientist", initial_observation="Find evidence.")
    return env, backend


def action(tool="bio_retrieve", candidate="PERT_A"):
    return {
        "id": "bundle-call",
        "function": {
            "name": tool,
            "arguments": {"candidate_ids": [candidate], "evidence_kinds": ["gene"]},
        },
    }


def test_socket_steps_canonical_environment_and_closes_endpoint(tmp_path):
    env, backend = setup_environment(tmp_path)
    endpoint = tmp_path / "endpoint.json"
    owner = RuntimeEnvironmentSocket(env, endpoint)
    try:
        bridge = EnvironmentSocketToolBridge(endpoint)
        result = bridge.dispatch(action(), None)
        payload = result.observation_payload()
        assert payload["exit_code"] == 0
        assert json.loads(payload["stdout"])["result"]["record_count"] == 3
        assert len(owner.transitions) == 1
        assert len(backend.requests) == 1
        bridge.dispatch(action(candidate="not-granted"), None)
        assert len(backend.requests) == 1
    finally:
        owner.close()
        env.close()
    assert not endpoint.exists()


def test_unknown_tool_and_exhausted_budget_do_not_execute(tmp_path):
    env, backend = setup_environment(tmp_path, limit=1)
    try:
        env.step(action(tool="state_predict"))
        assert not backend.requests
    finally:
        env.close()

    other = tmp_path / "other"
    other.mkdir()
    env, backend = setup_environment(other, limit=1)
    owner = RuntimeEnvironmentSocket(env, other / "endpoint.json")
    try:
        bridge = EnvironmentSocketToolBridge(other / "endpoint.json")
        bridge.dispatch(action(), None)
        bridge.dispatch(action(), None)
        assert len(backend.requests) == 1
    finally:
        owner.close()
        env.close()


def test_bad_snapshot_fails_before_environment_start(tmp_path):
    with pytest.raises(RuntimeError, match="not JSON"):
        setup_environment(tmp_path, payload=b'{"broken":\n')


@pytest.mark.parametrize("failure", ["compose", "run", "close"])
def test_episode_closes_environment_after_runtime_failure(tmp_path, monkeypatch, failure):
    from examples.bio import tool_bundle_runtime as composition

    payload = _payload()
    (tmp_path / "snapshot.jsonl").write_bytes(payload)
    raw = config_payload()
    raw["retrieval"]["snapshot"] = {
        "path": "snapshot.jsonl",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))
    closed = []

    class Environment:
        def close(self):
            closed.append("environment")

    class Runtime:
        def run(self, task):
            raise RuntimeError("run failed")

        def close(self):
            closed.append("runtime")
            if failure == "close":
                raise RuntimeError("close failed")

    def compose(*args, **kwargs):
        if failure == "compose":
            raise RuntimeError("compose failed")
        return Runtime()

    monkeypatch.setattr(composition, "build_bundle_environment", lambda *a, **kw: Environment())
    monkeypatch.setattr(composition, "compose_external_runtime", compose)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        composition.run_tool_bundle_episode(
            config, run_root=tmp_path / "run", agent="claude_code", model="test", prompt="Find."
        )
    assert closed == (["environment"] if failure == "compose" else ["runtime", "environment"])


def test_external_runtime_owns_socket_and_uses_resolved_grants(tmp_path, monkeypatch):
    from alphaapollo.reasoning.agents.model.base import ToolCall
    from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
        ENVIRONMENT_SOCKET_NAME,
    )
    from alphaapollo.reasoning.runtime.external_agent_runtime import (
        ExternalEvent,
        ExternalRunOutcome,
    )
    from examples.bio import tool_bundle_runtime as composition

    raw = config_payload()
    raw["candidate_ids"] = ["PERT_A", "PERT_B"]
    payload = _payload()
    (tmp_path / "snapshot.jsonl").write_bytes(payload)
    raw["retrieval"]["snapshot"] = {
        "path": "snapshot.jsonl",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    raw["retrieval"]["record_count"] = 4
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))
    backend = _RetrievalBackend()
    build = composition.build_bundle_environment
    monkeypatch.setattr(
        composition,
        "build_bundle_environment",
        lambda *a, **kw: build(*a, **kw, manager=_Manager(backend)),
    )
    endpoints = []

    class Session:
        def run(self, task, *, workspace):
            assert task.tools == ("bio_retrieve",)
            endpoint = workspace / ENVIRONMENT_SOCKET_NAME
            endpoints.append(endpoint)
            result = EnvironmentSocketToolBridge(endpoint).dispatch(action(), None)
            observation = result.observation_payload()
            assert observation["ok"] is True
            assert json.loads(observation["stdout"])["result"]["record_count"] == 3
            call = ToolCall(
                id="bundle-call",
                name="bio_retrieve",
                arguments=json.dumps(action()["function"]["arguments"]),
            )
            return ExternalRunOutcome(
                final_text="Evidence received.",
                events=(
                    ExternalEvent(kind="tool_call", tool_call=call),
                    ExternalEvent(
                        kind="tool_result",
                        call_id=call.id,
                        tool_id=call.name,
                        content=json.dumps(observation),
                    ),
                    ExternalEvent(kind="message", content="Evidence received."),
                ),
            )

        def close(self):
            pass

    from alphaapollo.reasoning.runtime import external

    def factory(agent, options):
        assert agent == "claude_code"
        assert options["tools"] == [] or options["tools"] == ()
        assert "--environment-socket" in options["mcp_servers"]["alphaapollo"]["args"]
        return Session

    monkeypatch.setattr(external, "session_factory", factory)
    result = composition.run_retrieval_episode(
        config,
        run_root=tmp_path / "run",
        agent="claude_code",
        model="test",
        prompt="Find evidence.",
    )
    assert result.final_text == "Evidence received."
    assert backend.requests
    assert endpoints and all(not endpoint.exists() for endpoint in endpoints)
