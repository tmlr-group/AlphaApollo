"""Composition regressions using constructed configs and an in-memory MCP transport."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import alphaapollo.common.execution.tools.robotics.mcp as mcp
from alphaapollo.workflows._robotics import providers
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import compose_robotics_evaluation_resources
from tests.workflows.test_robotics_resources import _agent_raw_config, _install_healthy_policy
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


class _Client:
    def __init__(self, endpoint: str, *, default_timeout_s: float) -> None:
        self.endpoint = endpoint
        self.default_timeout_s = default_timeout_s
        self.close_calls = 0

    def call_tool(self, name: str, arguments: object, **kwargs: Any) -> object:
        raise AssertionError("composition must not invoke perception")

    def close(self) -> None:
        self.close_calls += 1


# Captured from composition before the resolved-spec refactor. These fixtures
# pin serialized method identity, including omitted fields, not a live model.
@pytest.mark.parametrize(
    ("workflow", "override", "perception", "expected_digest"),
    [
        (False, False, None, "54bb5c2f99ab1cf8e443acc9a6fc38d7c25b758e42139dbe6b73dff4013d0372"),
        (False, False, "fake", "3781412f638e4f3ebbdc6c23f6f3511b2a156eb039edae73a38878b8532a87bb"),
        (False, False, "mcp", "672c5bda541b7a6403614d4f1bc605b14f0923f28292a9f27eb3fa4508a60ad7"),
        (False, True, None, "286328d88205e06a5dffb9e8dd0913964d6acfab16b0aa78fbd52da909db0070"),
        (False, True, "fake", "e5d8bea21fc658474f2f03033c3291ebbf8dc99d20dbb362cc1503b968bfdcf9"),
        (False, True, "mcp", "ae62d833a37aebb72c17018788f996d034da95874f6aa73affd77b294fc5fded"),
        (True, False, None, "44cdae68a46b28279beac53d04f0353158b8244b083d39d3d554512e1ecf5b68"),
        (True, False, "fake", "6778a16ebf71467ef1d188d43858041d487712e3e0f4073f95962d97413a146d"),
        (True, False, "mcp", "76a2e474327850fae29b8da189190af15f160cbc5afeaf97403e04f9c8ad88bc"),
        (True, True, None, "7971ef0fe24edee97ff5cb5b6b9d091f8cb532a377903b23fca3f7bdd0e235ac"),
        (True, True, "fake", "bda3e22fd6fb43234631423416ea9d0c44182c74271f6944684bb4e59e878980"),
        (True, True, "mcp", "17640fb60a31e932ca50c1dfbc458238d42d25a83fbda8309339d4cdb4feb9b0"),
    ],
)
def test_composed_limits_and_method_identity_remain_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow: bool,
    override: bool,
    perception: str | None,
    expected_digest: str,
) -> None:
    raw = (
        _workflow_raw_config(tmp_path)
        if workflow
        else _agent_raw_config(tmp_path, ["vla_act", "finish"])
    )
    if override:
        raw["driver"]["options"].update(max_vla_actions=17, tool_timeout_s=7)
        for resource in raw["runtimes"].values():
            resource["options"]["max_turns"] = 9
    if perception is not None:
        for name, resource in raw["runtimes"].items():
            if name != "judge_runtime":
                resource["options"]["tools"].append("segment")
        raw["driver"]["options"]["perception"] = {
            "type": perception,
            "options": {}
            if perception == "fake"
            else {
                "endpoint": "http://127.0.0.1:1/mcp",
                "provider": "sam3",
                "model": "facebook/sam3",
            },
        }
    _install_healthy_policy(monkeypatch)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _Client)
    with compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
        method = resources.method
        session = (
            resources.evaluation_method._session
            if workflow
            else resources.evaluation_method._runner
        )
        assert session._max_vla_actions == method["max_vla_actions"] == (17 if override else 25)
        assert session._tool_timeout_s == method["tool_timeout_s"] == (7 if override else None)
        expected_turns = 12 if workflow else (9 if override else 6)
        assert session._runtime_max_turns == method["max_turns"] == expected_turns
        action_spec = next(spec for spec in session.tool_specs() if spec.tool_id == "vla_act")
        assert (
            action_spec.parameters["properties"]["max_actions"]["maximum"]
            == (method["max_vla_actions"])
        )
        assert ("perception" in method) == (perception is not None)
        if perception == "mcp":
            client = session._perception_provider.client
            assert client.default_timeout_s == 30.0
            assert method["perception"]["config"]["timeout_s"] is None
        digest = hashlib.sha256(
            json.dumps(method, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert digest == expected_digest
    if perception == "mcp":
        assert client.close_calls == 1


def test_perception_overrides_reach_provider_and_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _Client)
    spec = providers._perception_spec(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://127.0.0.1:1/mcp",
                "provider": "sam3",
                "model": "facebook/sam3",
                "segment_tool_name": "segment_custom",
                "detect_tool_name": "detect_custom",
                "timeout_s": 11,
            },
        },
        require_model=True,
    )
    provider = spec.build()
    try:
        assert provider.provider == spec.identity()["provider"] == "sam3"
        assert provider.model == spec.identity()["model"] == "facebook/sam3"
        assert spec.identity()["config"] == {
            "segment_tool_name": provider.segment_tool_name,
            "detect_tool_name": provider.detect_tool_name,
            "timeout_s": provider.client.default_timeout_s,
        }
        assert provider.segment_tool_name == "segment_custom"
        assert provider.detect_tool_name == "detect_custom"
        assert provider.client.default_timeout_s == 11
    finally:
        provider.close()


def test_failed_perception_construction_closes_the_acquired_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client("http://127.0.0.1:1/mcp", default_timeout_s=30)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", lambda *args, **kwargs: client)

    def fail_provider(*args: object, **kwargs: object) -> object:
        raise RuntimeError("provider construction failed")

    monkeypatch.setattr(mcp, "MCPPerceptionProvider", fail_provider)
    spec = providers._perception_spec(
        {"type": "mcp", "options": {"endpoint": client.endpoint, "provider": "sam3"}}
    )
    assert client.close_calls == 0
    with pytest.raises(RuntimeError, match="provider construction failed"):
        spec.build()
    assert client.close_calls == 1
