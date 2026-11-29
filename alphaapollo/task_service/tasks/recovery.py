"""Application-owned read boundary and worker lease; never replay effects.

The continuation policy allows one fresh answer generation and zero new tool
calls. It does not restore provider state or broaden the original turn budget.
"""

import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from alphacore.hashing import file_sha256
from alphacore.identity import component_identity, measure_package

import alphaapollo
from alphaapollo.task_service.storage import read_json
from alphaapollo.tool_execution.tools.readonly import ReadOnlyWorkspaceExecutor
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.setup.environment import _default_continuation_messages


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def execution_lease(state):
    lease = (state / ".execution.lock").open("a")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lease.close()
        return None
    return lease


def supports_boundary(recipe):
    return recipe["environment"]["type"] == "local_readonly" and supports_conversation(recipe)


def supports_conversation(recipe):
    workflow = recipe["workflow"]
    return (
        recipe["environment"]["type"] in {"local_readonly", "local_python"}
        and len(workflow["steps"]) == 1
        and workflow["steps"][0]["kind"] == "agent"
        and not workflow["steps"][0].get("input_template")
        and len(workflow["roles"]) == 1
        and workflow["roles"][0]["target"] == "solver"
        and not workflow["roles"][0].get("input_template")
        and not workflow["roles"][0].get("model")
        and not workflow.get("transitions")
        and not recipe.get("verifiers")
        and recipe["runtimes"]["solver"]["options"]["max_turns"] >= 2
    )


def binding(recipe, prompt):
    """Exact local reuse identity in addition to the historical config digest."""
    if not supports_conversation(recipe):
        raise ValueError("Continuation requires one read-only solver step with remaining turns.")
    raw = copy.deepcopy(recipe)
    raw["output"].pop("directory", None)
    backend = raw["runtimes"]["solver"]["options"]["backend"]["options"]
    local = backend["local_profile"]
    local.pop("dispatch_deadline", None)
    options = raw["environment"]["options"]
    workspace = ReadOnlyWorkspaceExecutor(options["workspace_root"], options["files"])
    workspace.close()
    root = os.stat(options["workspace_root"], follow_symlinks=False)
    package = Path(alphaapollo.__file__).parent
    app = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".js", ".html", ".css"}:
            app.update(str(path.relative_to(package)).encode())
            app.update(path.read_bytes())
    artifact = Path(local["artifact_path"])
    model_hash = file_sha256(artifact)
    if model_hash != local["artifact"]["sha256"]:
        raise ValueError("Model artifact changed; continuation refused.")
    return {
        "config_digest": config_digest(parse_run_config(recipe)),
        "effective_recipe_sha256": digest(raw),
        "prompt_sha256": digest(prompt),
        "application_sha256": app.hexdigest(),
        "components": {"alphacore": component_identity(), "alphacore_gui": _gui_identity()},
        "python": [sys.executable, sys.version],
        "package_origin": str(package.resolve()),
        "workspace": {"device": root.st_dev, "inode": root.st_ino, "files": options["files"]},
        "artifact_sha256": model_hash,
        "server_manifest_sha256": hashlib.sha256(
            Path(local["server_manifest"]).read_bytes()
        ).hexdigest(),
    }


def _gui_identity():
    if importlib.util.find_spec("alphacore_gui") is None:
        return None
    import alphacore_gui

    return measure_package(alphacore_gui, "alphacore-gui")


def read_checkpoint(folder):
    try:
        return _read_checkpoint(folder)
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError) as exc:
        raise ValueError("Read boundary is malformed; original evidence was preserved.") from exc


def _read_checkpoint(folder):
    record = read_json(folder, "read-boundary.json")
    if not isinstance(record, dict):
        raise ValueError("Read boundary must be an object.")
    content = {k: v for k, v in record.items() if k != "sha256"}
    if record.get("version") != 1 or record.get("sha256") != digest(content):
        raise ValueError("Read boundary is malformed or its digest changed.")
    if record.get("task_id") != folder.name or record.get("policy") != "one_answer_no_tools":
        raise ValueError("Read boundary belongs to another task or unsupported policy.")
    turn = record["turn"]
    response = turn["generation_response"]
    request = turn["generation_request"]
    transition = turn["environment_transition"]
    calls = response["tool_calls"]
    result = transition["metadata"].get("tool_response", {})
    tool_request = transition["metadata"].get("tool_request", {})
    messages = request["messages"]
    if (
        not isinstance(messages, list)
        or len(messages) not in {1, 2}
        or any(not isinstance(message, dict) for message in messages)
        or messages[-1].get("role") != "user"
        or (len(messages) == 2 and messages[0].get("role") != "system")
    ):
        raise ValueError("Read boundary has an invalid initial conversation.")
    if (
        turn["index"] != 0
        or len(calls) != 1
        or calls[0]["function"]["name"] != "read"
        or result.get("tool_id") != "read"
        or result.get("call_id") != calls[0]["id"]
        or result.get("exit_code") != 0
        or tool_request.get("call_id") != calls[0]["id"]
        or tool_request.get("tool_id") != "read"
        or tool_request.get("arguments") != json.loads(calls[0]["function"]["arguments"])
        or response["request_id"] != request["request_id"]
        or response["group_id"] != request["group_id"]
        or transition["done"] is not False
        or transition["response_format_valid"] is not True
        or transition["env_action_valid"] is not True
        or record.get("consumed_turns") != 1
        or record.get("remaining_generation_limit") != 1
        or record.get("additional_tool_limit") != 0
        or record.get("dispatch_stopped_at_boundary") is not True
        or not record["messages"]
    ):
        raise ValueError("Boundary is not a confirmed first read.")
    expected = request["messages"] + list(
        _default_continuation_messages(SimpleNamespace(**response), SimpleNamespace(**transition))
    )
    if record["messages"] != expected:
        raise ValueError("Saved conversation differs from the committed turn.")
    return record


def validate_resume(folder, recipe, prompt):
    if not supports_boundary(recipe):
        raise ValueError("Saved-read resume requires a read-only profile.")
    if any((folder / "operations").glob("*.json")):
        raise ValueError("Reconciliation required: operation receipts forbid automatic reuse.")
    record = read_checkpoint(folder)
    request = record["turn"]["generation_request"]
    step = recipe["workflow"]["steps"][0]["id"]
    if (
        request["request_id"] != f"{folder.name}:branch-0:{step}:iteration-1:0"
        or request["model"] != recipe["runtimes"]["solver"]["options"]["model"]
        or request["messages"][-1] != {"role": "user", "content": prompt}
    ):
        raise ValueError("Saved read request does not belong to this input and model.")
    if record["binding"] != binding(recipe, prompt):
        raise ValueError(
            "Application, configuration, model, interpreter or workspace changed. "
            "Start a new attempt."
        )
    return record
