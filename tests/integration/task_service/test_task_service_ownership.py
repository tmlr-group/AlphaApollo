"""Legacy business imports retain one service and historical record ownership."""

import importlib
import pickle
import subprocess
import sys

import pytest

OWNERS = {
    "api": "api",
    "tasks.capabilities": "tasks.capabilities",
    "context": "conversations.context",
    "tasks.control": "tasks.control",
    "conversations": "conversations",
    "migrate": "migrate",
    "models": "models.manager",
    "notes": "conversations.notes",
    "tasks.progress": "tasks.progress",
    "projection": "display_data",
    "conversations.evidence": "conversations.evidence",
    "tasks.recovery": "tasks.recovery",
    "service": "service",
    "conversations.transitions": "conversations.transitions",
    "storage": "storage",
    "tasks.worker": "tasks.worker",
}


@pytest.mark.parametrize("name", OWNERS.values())
def test_business_module_is_task_service_owned(name):
    module = importlib.import_module(f"alphaapollo.task_service.{name}")
    assert module.__name__ == f"alphaapollo.task_service.{name}"
    assert "/task_service/" in module.__file__


def test_public_api_keeps_wire_version_and_canonical_record_identity():
    from alphaapollo.task_service.api import WORKBENCH_API_VERSION, ResourceResponse

    assert WORKBENCH_API_VERSION == 1
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(b"calphaapollo.workbench.api\nResourceResponse\n.")
    response = ResourceResponse(200, {"api_version": 1, "tasks": []})
    assert pickle.loads(pickle.dumps(response)) == response


def test_service_api_uses_task_service_implementation():
    from alphaapollo.task_service import api, service

    assert api.TaskService is service.TaskService
    assert service.TaskService.__module__ == "alphaapollo.task_service.service"


def test_package_import_does_not_start_service_or_optional_providers():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphacore', 'alphadiana', 'alphahebe',
            'alphaapollo.workflows', 'alphaapollo.task_service.service',
            'alphaapollo.task_service.api')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import alphaapollo.task_service
assert alphaapollo.task_service.API_VERSION == 1
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_task_service_migration_entry_has_cli_help():
    result = subprocess.run(
        [sys.executable, "-I", "-m", "alphaapollo.task_service.migrate", "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
