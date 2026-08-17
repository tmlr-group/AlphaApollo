"""Package ownership and compatibility tests for Apollo-Bio."""

from __future__ import annotations

import json
from importlib import import_module

import pytest

from alphaapollo.workflows.bio.ui.run_view import build_view

loop = import_module("alphaapollo.workflows.bio.loop")
score = import_module("alphaapollo.workflows.bio.score")
task = import_module("alphaapollo.workflows.bio.task")
vc = import_module("alphaapollo.workflows.bio.vc")
legacy_loop = import_module("alphaapollo.workflows.bio.legacy.loop")
legacy_score = import_module("alphaapollo.workflows.bio.legacy.score")
legacy_task = import_module("alphaapollo.workflows.bio.legacy.task")
legacy_vc = import_module("alphaapollo.workflows.bio.legacy.vc")


def test_legacy_facades_reexport_the_quarantined_implementations() -> None:
    assert task.Task is legacy_task.Task
    assert task.make_task is legacy_task.make_task
    assert score.score is legacy_score.score
    assert vc.Prediction is legacy_vc.Prediction
    assert vc.state_predict is legacy_vc.state_predict
    assert loop.run_loop is legacy_loop.run_loop
    assert loop.external_proposer is legacy_loop.external_proposer


def test_run_view_refuses_mixed_current_and_legacy_manifests(tmp_path) -> None:
    (tmp_path / "demo_run.json").write_text(json.dumps({}))
    (tmp_path / "summary.json").write_text(json.dumps({}))

    with pytest.raises(ValueError, match="both demo_run.json and summary.json"):
        build_view(tmp_path)


def test_run_view_refuses_a_directory_without_a_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no supported Apollo-Bio manifest"):
        build_view(tmp_path)
