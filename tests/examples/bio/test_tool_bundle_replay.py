"""Replay retains original evidence while comparing scientific content."""

import json

from examples.bio.tool_bundle_replay import run_replay_check
from tests.common.execution.tools.bio.test_analysis import _AnalysisManager
from tests.examples.bio.test_tool_bundle_foundation import BundleBackend, captured_config


def test_six_tool_replay_preserves_envelopes_with_distinct_transport_ids(tmp_path):
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(captured_config(tmp_path)))
    report = run_replay_check(
        config, tmp_path / "checks", manager=_AnalysisManager(BundleBackend())
    )
    assert report["status"] == "execution_replay_passed"
    assert report["model_acceptance"] == "not_run"
    assert report["input_origin"] == "constructed"
    from tests.examples.bio.test_tool_bundle_real import assert_native_science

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
