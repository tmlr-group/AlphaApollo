"""Prepared public assets remain bound when projected into a tool workspace."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.workspace_binding import validate_workspace_binding
from examples.math.ale_bench.run import bind_images


@pytest.fixture
def prepared(tmp_path):
    root = Path(__file__).resolve().parents[4]
    config = parse_run_config(
        compose_config_mapping(root / "examples/math/ale_bench/config_apollo_pi.yaml"),
        base_dir=tmp_path,
    )
    assets = tmp_path / "prepared/images"
    assets.mkdir(parents=True)
    payload = b"public image bytes"
    (assets / "statement.png").write_bytes(payload)
    frame = {
        "path": "images/statement.png",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    item = WorkflowInput(
        input_id="ahc001",
        problem="Original public statement",
        metadata={
            "public_asset_directory": str(assets.parent),
            "public_assets": {"statement_images": [{"frames": [frame]}]},
        },
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = AgentTask("call", "system", "prompt", metadata={"workflow_input_id": "ahc001"})
    return config, item, task, workspace, assets / "statement.png"


def test_stages_only_declared_images_without_rewriting_provenance(prepared):
    config, item, task, workspace, image = prepared
    (image.parent / "private.txt").write_text("never copy")
    bound, inputs, binding = bind_images(config, (item,))
    validate_workspace_binding(bound, binding)
    binding.prepare(task, workspace)
    binding.prepare(task, workspace)
    assert inputs[0].problem == item.problem
    assert inputs[0].metadata["public_assets"] == item.metadata["public_assets"]
    assert item.metadata["public_asset_directory"] != "public-assets"
    assert inputs[0].metadata["public_asset_directory"] == "public-assets"
    assert (workspace / "public-assets/images/statement.png").read_bytes() == image.read_bytes()
    assert not list(workspace.rglob("private.txt"))


def test_changed_prepared_bytes_fail_before_staging(prepared):
    config, item, task, workspace, image = prepared
    _, _, binding = bind_images(config, (item,))
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Prepared public image changed"):
        binding.prepare(task, workspace)
    assert not list(workspace.iterdir())


def test_workspace_symlink_cannot_write_outside_the_task(prepared, tmp_path):
    config, item, task, workspace, _ = prepared
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "public-assets").symlink_to(outside, target_is_directory=True)
    _, _, binding = bind_images(config, (item,))
    with pytest.raises(ValueError, match="destination escapes"):
        binding.prepare(task, workspace)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("path", ["../statement.png", "/tmp/statement.png"])
def test_invalid_declared_paths_are_rejected(prepared, path):
    config, item, task, workspace, _ = prepared
    item = replace(
        item,
        metadata={
            **item.metadata,
            "public_assets": {"statement_images": [{"frames": [{"path": path}]}]},
        },
    )
    _, _, binding = bind_images(config, (item,))
    with pytest.raises(ValueError, match="Invalid public image path"):
        binding.prepare(task, workspace)
