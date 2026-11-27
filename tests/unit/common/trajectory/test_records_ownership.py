"""Canonical record identity, historical refusal and packaged resources."""

import importlib
import importlib.resources
import json
import pickle
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "episode",
        "metrics",
        "recorder",
        "schemas",
        "events",
        "store",
        "recorder.contracts",
        "recorder.episode",
        "recorder.replay",
        "recorder.sanitize",
        "recorder.sinks",
    ],
)
def test_trajectory_leaf_is_owned_by_records(name):
    module = importlib.import_module("alphaapollo.records.trajectory." + name)
    assert module.__name__ == "alphaapollo.records.trajectory." + name
    assert "/records/trajectory/" in module.__file__


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("alphaapollo.common.trajectory.schemas", "TrajectoryEvent"),
        ("alphaapollo.workflows.records", "WorkflowInput"),
        ("alphaapollo.workflows.persistence", "IncrementalWorkflowRecorder"),
    ],
)
def test_historical_record_class_paths_are_explicitly_retired(module, symbol):
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(("c" + module + "\n" + symbol + "\n.").encode())


def test_cold_record_imports_do_not_construct_optional_consumers():
    code = r"""
import importlib, importlib.abc, pickle, sys
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'alphadiana', 'alphahebe', 'torch', 'mujoco', 'rdkit'}:
            raise AssertionError('unexpected optional import: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
for name, symbol, owner in [
    (
        'alphaapollo.records.trajectory.schemas',
        'TrajectoryEvent',
        'alphaapollo.records.trajectory.events',
    ),
    ('alphaapollo.records.workflow', 'WorkflowInput', 'alphaapollo.records.workflow.models'),
    (
        'alphaapollo.records.workflow.checkpoints',
        'IncrementalWorkflowRecorder',
        'alphaapollo.records.workflow.checkpoints',
    ),
]:
    value = getattr(importlib.import_module(name), symbol)
    assert value.__module__ == owner
    assert value is getattr(importlib.import_module(owner), symbol)
    assert pickle.loads(("c" + name + "\n" + symbol + "\n.").encode()) is value
    assert pickle.loads(pickle.dumps(value)) is value
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], text=True, capture_output=True, timeout=20, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_packaged_schema_matches_record_model():
    from alphaapollo.records.trajectory.events import TrajectoryEvent

    schema = (
        importlib.resources.files("alphaapollo.records.trajectory")
        .joinpath("schemas/trajectory_event.json")
        .read_bytes()
    )
    assert json.loads(schema) == TrajectoryEvent.model_json_schema()


def test_workflow_public_contract_keeps_record_identity():
    import alphaapollo.workflows as workflow
    from alphaapollo.records.workflow import StepResult, WorkflowInput, WorkflowResult

    assert workflow.WorkflowInput is WorkflowInput
    assert workflow.StepResult is StepResult
    assert workflow.WorkflowResult is WorkflowResult
    assert pickle.loads(pickle.dumps(WorkflowInput)) is WorkflowInput
