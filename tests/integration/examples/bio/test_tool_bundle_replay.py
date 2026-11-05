"""Replay retains original evidence while comparing scientific content."""

import json

import pytest

from alphaapollo.tool_execution import ArtifactStore
from examples.bio.tool_bundle_config import FIRST_RELEASE_TOOL_IDS
from examples.bio.tool_bundle_replay import run_replay_check, scientific_projection
from tests.integration.examples.bio.test_tool_bundle_foundation import (
    BundleBackend,
    captured_config,
)
from tests.unit.common.execution.tools.bio.test_analysis import _AnalysisManager


@pytest.mark.parametrize("failure", ["init", "socket", "close"])
def test_replay_closes_environment_after_endpoint_failure(tmp_path, monkeypatch, failure):
    from examples.bio import tool_bundle_replay as replay

    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(captured_config(tmp_path)))
    closed = []

    class Environment:
        def init(self, **kwargs):
            if failure == "init":
                raise RuntimeError("init failed")

        def close(self):
            closed.append("environment")

    class Socket:
        def __init__(self, *args):
            if failure == "socket":
                raise RuntimeError("socket failed")

        def close(self):
            closed.append("socket")
            raise RuntimeError("close failed")

    monkeypatch.setattr(replay, "build_bundle_environment", lambda *a, **kw: Environment())
    monkeypatch.setattr(replay, "RuntimeEnvironmentSocket", Socket)

    # Dispatch is outside this cleanup test; stop after both owners are registered.
    def stop_dispatch(*args):
        raise RuntimeError("dispatch failed")

    monkeypatch.setattr(replay, "EnvironmentSocketToolBridge", stop_dispatch)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        run_replay_check(config, tmp_path / "checks")
    assert closed == (["socket", "environment"] if failure == "close" else ["environment"])


def test_six_tool_replay_preserves_envelopes_with_distinct_transport_ids(tmp_path):
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(captured_config(tmp_path)))
    report = run_replay_check(
        config, tmp_path / "checks", manager=_AnalysisManager(BundleBackend())
    )
    assert report["status"] == "execution_replay_passed"
    assert report["model_acceptance"] == "not_run"
    assert report["input_origin"] == "constructed"
    from tests.integration.examples.bio.test_tool_bundle_real import assert_native_science

    assert_native_science(json.loads(config.read_text()), tmp_path, report["tools"])
    first = json.loads((tmp_path / "checks/replay-0/observations.json").read_text())
    second = json.loads((tmp_path / "checks/replay-1/observations.json").read_text())
    assert (
        first["differential_expression"]["call_id"] != second["differential_expression"]["call_id"]
    )
    assert (
        first["differential_expression"]["artifacts"]
        != second["differential_expression"]["artifacts"]
    )


@pytest.mark.parametrize("tool", FIRST_RELEASE_TOOL_IDS)
def test_projection_rejects_changed_scientific_observation(tmp_path, tool):
    raw = captured_config(tmp_path)
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))
    run_replay_check(config, tmp_path / "checks", manager=_AnalysisManager(BundleBackend()))
    observation = json.loads((tmp_path / "checks/replay-0/observations.json").read_text())[tool]
    body = json.loads(observation["stdout"])
    data = body if tool == "response_matrix_inspect" else body["result"]
    if tool == "response_matrix_inspect":
        data["shape"][0] += 1
    elif tool == "feature_lookup":
        data["rows"][0]["resolved_feature_id"] = "OTHER"
    elif tool == "anndata_qc":
        data["rows"][0]["mean_library_size"] += 1
    elif tool == "differential_expression":
        data["rows"][0]["effect_size"] += 1
    elif tool == "pathway_enrich":
        data["rows"][0]["score"] += 1
    else:
        data["rows"][0]["title"] = "Changed scientific evidence"
    observation["stdout"] = json.dumps(body)
    image = raw["retrieval" if tool == "bio_retrieve" else "foundation"]["image"]
    with pytest.raises(ValueError, match="disagrees"):
        scientific_projection(
            tool,
            observation,
            ArtifactStore(tmp_path / "checks/replay-0/artifacts"),
            expected_inputs={},
            image=image,
        )
