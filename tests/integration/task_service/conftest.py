"""Public synthetic evidence and task-owned HTTP fixtures; no model download."""

import json
import threading
from pathlib import Path

import pytest
import yaml

from alphaapollo.workbench.http import WorkbenchServer
from alphaapollo.workbench.service import TaskService
from alphaapollo.workbench.storage import atomic_json
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import parse_run_config

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def evidence(tmp_path):
    raw = yaml.safe_load((ROOT / "examples/basic/local_inference/workflow.yaml").read_text())
    raw["output"]["directory"] = str(tmp_path / "run")
    raw["runtimes"]["solver"]["options"]["backend"] = {
        "type": "fake",
        "options": {"text": "<script>untrusted</script> 5"},
    }
    run_workflow(parse_run_config(raw), inputs=[WorkflowInput("synthetic", "What is 2 + 3?")])
    atomic_json(
        tmp_path / "run" / "local-run.json",
        {
            "status": "completed",
            "config_digest": "fixture",
            "effective_configuration": raw,
            "apollo": {"revision": "fixture", "origin": "/private/CANARY"},
            "gold_answer": "CANARY",
            "evaluator": {"answer": "CANARY"},
        },
    )
    return tmp_path / "run"


@pytest.fixture
def registry(tmp_path, evidence):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "projects": [
                    {
                        "id": "local",
                        "name": "Synthetic fixtures",
                        "profiles": [],
                        "runs": [{"id": "prior", "directory": str(evidence)}],
                    }
                ],
            }
        )
    )
    return path


@pytest.fixture
def service(registry, tmp_path):
    service = TaskService(registry, tmp_path / "state")
    yield service
    service.shutdown()


@pytest.fixture
def server(service):
    server = WorkbenchServer(service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)
