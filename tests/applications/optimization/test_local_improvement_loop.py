"""Four real packages and HTTP transport; only model text is deterministic."""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from alphahebe.runs import RunRepository

from scripts import check_improvement_loop

HOLDOUT = check_improvement_loop.HOLDOUT


@pytest.fixture
def endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if request["model"] == "reflection-fixture":
                content = (
                    "<IMPROVED_VARIABLE>Add the operands. "
                    "Return only the integer.</IMPROVED_VARIABLE>"
                )
            else:
                system = " ".join(
                    m["content"] for m in request["messages"] if m["role"] == "system"
                )
                problem = " ".join(m["content"] for m in request["messages"] if m["role"] == "user")
                operands = re.search(r"Compute (\d+) \+ (\d+)\.", problem)
                assert operands is not None
                content = (
                    str(sum(map(int, operands.groups()))) if "Add the operands" in system else "0"
                )
            body = json.dumps(
                {
                    "id": f"fixture-{len(requests)}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_real_search_holdout_promotion_restart_and_explicit_loading(tmp_path, endpoint):
    url, requests = endpoint
    identity = tmp_path / "model-identity.json"
    identity.write_text(json.dumps({"provider": "deterministic-http-fixture-v1"}))
    output = tmp_path / "run"
    command = [
        sys.executable,
        "-I",
        check_improvement_loop.__file__,
        "--output",
        str(output),
        "--endpoint",
        url,
        "--model",
        "task-fixture",
        "--reflection-model",
        "reflection-fixture",
        "--model-identity",
        str(identity),
    ]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads((output / "acceptance.json").read_text())
    assert result["reason"] == "higher_promotion_score"
    assert result["incumbent"]["score"] == 0
    assert result["candidate"]["score"] == 1
    assert result["search"]["request_timeout_s"] == 30
    assert result["search"]["reflection_request_timeout_s"] == 60
    assert result["search"]["reflection_model"] == "reflection-fixture"
    assert result["next_execution"]["status"] == "completed"
    assert result["next_execution"]["final_answer"] == "23"
    assert result["next_execution"]["loaded_version"] == result["selected"]["version_id"]
    assert result["loaded_workflow_digest"] == result["selected"]["artifact_digest"]
    reflections = [request for request in requests if request["model"] == "reflection-fixture"]
    assert reflections
    for task in HOLDOUT:
        assert task.problem not in json.dumps(reflections)
    assert "ground_truth" not in json.dumps(requests)
    count = len(requests)
    completed = subprocess.run(
        [*command, "--resume"], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    repeated = json.loads((output / "acceptance.json").read_text())
    assert repeated == result
    assert len(requests) == count
    repository = RunRepository(output / "history")
    assert len(repository.list_versions("local-loop")) == 2
    assert len(repository.list_executions("local-loop")) == 2
    assert len(repository.list_selections("local-loop")) == 1
    # Actual request evidence identifies the prompt loaded from the persisted candidate.
    trajectory = (output / "next-execution" / "trajectories.jsonl").read_text()
    assert "Add the operands" in trajectory
