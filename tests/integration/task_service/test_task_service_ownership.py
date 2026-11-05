"""Legacy business imports retain one service and historical record ownership."""

import importlib
import pickle
import subprocess
import sys

import pytest

OWNERS = {
    "api": "api",
    "capabilities": "capabilities",
    "context": "conversation_context",
    "control": "control",
    "conversations": "conversations",
    "migrate": "migrate",
    "models": "model_binding",
    "notes": "project_notes",
    "progress": "progress",
    "projection": "display_data",
    "python_evidence": "python_evidence",
    "recovery": "recovery",
    "service": "service",
    "setup_transition": "setup_transition",
    "storage": "storage",
    "worker": "worker",
}


@pytest.mark.parametrize(("old", "new"), OWNERS.items())
def test_legacy_business_module_is_canonical_owner(old, new):
    assert importlib.import_module(f"alphaapollo.workbench.{old}") is importlib.import_module(
        f"alphaapollo.task_service.{new}"
    )


def test_public_api_keeps_version_and_record_identity():
    from alphaapollo.task_service.api import WORKBENCH_API_VERSION, ResourceResponse
    from alphaapollo.workbench import API_VERSION

    assert API_VERSION == WORKBENCH_API_VERSION == 1
    assert pickle.loads(b"calphaapollo.workbench.api\nResourceResponse\n.") is ResourceResponse
    response = ResourceResponse(200, {"api_version": 1, "tasks": []})
    assert pickle.loads(pickle.dumps(response)) == response


def test_legacy_service_patch_reaches_canonical_api(monkeypatch):
    from alphaapollo.task_service import api, service
    from alphaapollo.workbench import service as legacy

    assert api.TaskService is service.TaskService is legacy.TaskService
    marker = object()
    monkeypatch.setattr(legacy, "LocalModels", marker)
    assert service.LocalModels is marker


@pytest.mark.parametrize("entry", ["alphaapollo.task_service", "alphaapollo.workbench"])
def test_package_import_does_not_start_service_or_optional_providers(entry):
    code = f"""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphacore', 'alphadiana', 'alphahebe',
            'alphaapollo.workflows', 'alphaapollo.task_service.service',
            'alphaapollo.task_service.api')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import importlib
assert importlib.import_module({entry!r}).API_VERSION == 1
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_legacy_migration_entry_preserves_core_cli_help():
    results = [
        subprocess.run(
            [sys.executable, "-I", "-m", f"alphaapollo.{owner}.migrate", "--help"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        for owner in ("workbench", "task_service")
    ]
    assert all(result.returncode == 0 for result in results), results
    assert results[0].stdout == results[1].stdout
    assert "usage:" in results[0].stdout
