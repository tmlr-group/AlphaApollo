"""Cold imports, durable class identity and packaged-resource ownership."""

from __future__ import annotations

import importlib
import importlib.resources
import json
import pickle
import subprocess
import sys

import pytest

LEAVES = (
    "episode",
    "metrics",
    "recorder",
    "schemas",
    "store",
    "_recorder.contracts",
    "_recorder.episode",
    "_recorder.replay",
    "_recorder.sanitize",
    "_recorder.sinks",
)


@pytest.mark.parametrize("suffix", LEAVES)
def test_trajectory_leaf_has_one_implementation(suffix):
    old = importlib.import_module("alphaapollo.common.trajectory." + suffix)
    new = importlib.import_module("alphaapollo.records.trajectory." + suffix)
    assert old is new


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("alphaapollo.workflows.records", "alphaapollo.records.workflow"),
        ("alphaapollo.workflows.persistence", "alphaapollo.records.persistence"),
        ("alphaapollo.reasoning._compatibility", "alphaapollo._compatibility"),
    ],
)
def test_other_record_and_compatibility_owners_are_exact_aliases(old, new):
    assert importlib.import_module(old) is importlib.import_module(new)


def test_public_trajectory_package_keeps_exports_and_patch_restoration(monkeypatch):
    old = importlib.import_module("alphaapollo.common.trajectory")
    new = importlib.import_module("alphaapollo.records.trajectory")
    assert old.__all__ == new.__all__
    for name in new.__all__:
        assert getattr(old, name) is getattr(new, name)
    original = new.TrajectoryStore
    sentinel = object()
    with monkeypatch.context() as patch:
        patch.setattr(old, "TrajectoryStore", sentinel)
        assert new.TrajectoryStore is sentinel
    assert old.TrajectoryStore is new.TrajectoryStore is original


@pytest.mark.parametrize("legacy_first", [False, True])
def test_cold_record_imports_do_not_construct_optional_consumers(legacy_first):
    code = f"""
import importlib, importlib.abc, pickle, sys
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'alphadiana', 'alphahebe', 'torch', 'mujoco', 'rdkit'}}:
            raise AssertionError('unexpected optional import: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
pairs = [
    ('alphaapollo.common.trajectory.schemas',
     'alphaapollo.records.trajectory.schemas', 'TrajectoryEvent'),
    ('alphaapollo.workflows.records', 'alphaapollo.records.workflow', 'WorkflowInput'),
    ('alphaapollo.workflows.persistence',
     'alphaapollo.records.persistence', 'IncrementalWorkflowRecorder'),
]
for old, new, symbol in pairs:
    names = (old, new) if {legacy_first!r} else (new, old)
    left, right = map(importlib.import_module, names)
    assert left is right
    assert pickle.loads(('c' + old + '\\n' + symbol + '\\n.').encode()) is getattr(right, symbol)
    value = getattr(right, symbol)
    assert value.__module__ == new
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_both_packaged_schema_locations_keep_exact_historical_json():
    from alphaapollo.records.trajectory.schemas import TrajectoryEvent

    snapshots = [
        importlib.resources.files(package).joinpath("json/trajectory_event.json").read_bytes()
        for package in ("alphaapollo.common.trajectory", "alphaapollo.records.trajectory")
    ]
    assert snapshots[0] == snapshots[1]
    assert json.loads(snapshots[1]) == TrajectoryEvent.model_json_schema()


def test_workflow_public_contract_keeps_record_identity():
    import alphaapollo.workflows as workflow
    from alphaapollo.records.workflow import StepResult, WorkflowInput, WorkflowResult

    assert workflow.WorkflowInput is WorkflowInput
    assert workflow.StepResult is StepResult
    assert workflow.WorkflowResult is WorkflowResult
    assert pickle.loads(pickle.dumps(WorkflowInput)) is WorkflowInput
