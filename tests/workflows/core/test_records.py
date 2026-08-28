from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.workflows.records import (
    RoboticsRunManifest,
    write_robotics_run_manifest,
)


def _manifest(**changes: object) -> RoboticsRunManifest:
    values: dict[str, object] = {
        "requested_scope": "diagnostic",
        "profile": {"id": "libero-profile", "digest": "a" * 64},
        "dataset": {"materialized_digest": "b" * 64},
        "evaluator": {"identity": "robot-evaluator-v1"},
        "schedule": {"digest": "c" * 64, "episodes": 1},
        "adapter": {"id": "libero-openpi", "source_revision": "deadbeef"},
        "deployment": {
            "type": "openpi",
            "lifecycle": "managed",
            "checkpoint_identity_verified": False,
        },
        "backend": {"type": "libero", "suite_version": "v1"},
        "method": {"type": "direct", "prediction_horizon": 10},
    }
    values.update(changes)
    return RoboticsRunManifest(**values)  # type: ignore[arg-type]


def test_run_manifest_write_is_idempotent_and_conflict_safe(tmp_path: Path) -> None:
    path = tmp_path / "run_manifest.json"
    manifest = _manifest()

    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    first_bytes = path.read_bytes()
    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    assert path.read_bytes() == first_bytes
    with pytest.raises(ValueError, match="non-resumable"):
        write_robotics_run_manifest(path, manifest, allow_existing=False)
    assert json.loads(path.read_text(encoding="utf-8"))["method_identity"] == (
        manifest.method_identity
    )

    with pytest.raises(ValueError, match="conflicts"):
        write_robotics_run_manifest(
            path,
            _manifest(method={"type": "agentic", "prediction_horizon": 10}),
        )
    assert path.read_bytes() == first_bytes
