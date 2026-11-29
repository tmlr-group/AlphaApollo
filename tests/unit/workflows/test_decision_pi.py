"""Decision-menu admission of the shipped ALE Pi workflow."""

import json
from pathlib import Path

import pytest

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError, compose_config_mapping, load_run_config

RECIPE = Path(__file__).resolve().parents[3] / "examples/math/ale_bench/config_apollo_pi.yaml"


def ale_menu(recipe):
    host = compose_config_mapping(recipe)
    workflow = host.pop("workflow")
    ops = []
    for role in workflow["roles"]:
        kind = "agent" if role["target"] in host["runtimes"] else "verifier"
        ops.append({"op": "role", "value": {**role, "kind": kind}})
    for step in workflow["steps"]:
        ops.append(
            {"op": "step", "value": {k: v for k, v in step.items() if k not in {"kind", "output"}}}
        )
        if step.get("output"):
            ops.append({"op": "output_step", "value": step["id"]})
    ops.extend({"op": "edge", "value": edge} for edge in workflow["transitions"])
    ops.append({"op": "entry_step", "value": workflow["entry_step"]})
    option = {"id": "ale", "description": "Apply official ALE workflow", "ops": ops}
    return {
        "version": 1,
        "name": workflow["name"],
        "model": "offline",
        "objective": "Configure ALE",
        "constraints": [],
        "host": host,
        "nodes": [{"id": "workflow", "question": "Which workflow?", "options": [option]}],
    }


@pytest.mark.parametrize(
    "recipe,reuse_session",
    [(RECIPE, True), (RECIPE, False), (RECIPE.with_name("config_iterative.yaml"), True)],
    ids=["pi-continued", "pi-fresh", "codex-continued"],
)
def test_select_ale_workflow(tmp_path, monkeypatch, recipe, reuse_session):
    monkeypatch.setenv("ALE_WORKSPACE_TOOL_IMAGE", "sha256:" + "a" * 64)
    manifest = ale_menu(recipe)
    manifest["host"]["scoring"] = None
    options = manifest["host"]["runtimes"]["solver"]["options"]
    options["reuse_session"] = reuse_session
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    config = decisions.decide(
        path,
        {"problem": "Public statement"},
        tmp_path / "out",
        endpoint="http://unused/v1/systemone",
    )
    baseline = load_run_config(recipe)
    assert config.workflow == baseline.workflow
    expected = dict(baseline.verifiers["benchmark"].options["config"])
    for key in ("data_dir", "upstream_root"):
        expected[key] = str((path.parent / expected[key]).resolve())
    assert config.verifiers["benchmark"].options["config"] == expected
    assert load_run_config(tmp_path / "out/run.yaml") == config
    if reuse_session:
        assert config.runtimes == baseline.runtimes
    assert config.runtimes["solver"].options["reuse_session"] is reuse_session
    assert config.runtimes["solver"].options["reuse_workspace"] is True


@pytest.mark.parametrize(
    "agent,workspace,expected",
    [("pi", False, "reuse_workspace"), ("claude_code", True, "Codex or Pi")],
)
def test_invalid_continuation_stops_before_request(
    tmp_path, monkeypatch, agent, workspace, expected
):
    # The second option is invalid even if the model would have chosen the first.
    manifest = ale_menu(RECIPE)
    options = manifest["nodes"][0]["options"]
    runtime = manifest["host"]["runtimes"]["solver"]
    invalid = {
        **runtime,
        "options": {**runtime["options"], "agent": agent, "reuse_workspace": workspace},
    }
    override = {"op": "runtime", "id": "solver", "value": invalid}
    options.append(
        {
            "id": "invalid",
            "description": "Invalid continuation",
            "ops": [*options[0]["ops"], override],
        }
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        decisions, "urlopen", lambda *a, **kw: pytest.fail("Called decision server")
    )
    with pytest.raises(ConfigError, match=expected):
        decisions.decide(
            path,
            {"problem": "Public statement"},
            tmp_path / "out",
            endpoint="http://unused/v1/systemone",
        )
