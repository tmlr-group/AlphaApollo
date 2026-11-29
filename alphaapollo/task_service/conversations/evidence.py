"""Permit reuse of settled Python evidence, never permission or effect replay."""

import hashlib
import json

from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.control import action_digest
from alphaapollo.tool_execution.environments.default.outcome import tool_call_metadata_rows
from alphaapollo.tool_execution.sandbox.approved_python import LIMITS


def validate_operations(folder, trajectory, recipe):
    paths = list((folder / "operations").glob("*.json"))
    calls = {}
    for turn in trajectory["turns"]:
        metadata = turn["environment_transition"]["metadata"]
        rows = {
            row.get("tool_request", {}).get("call_id"): row
            for row in tool_call_metadata_rows(metadata)
        }
        for call in turn["generation_response"]["tool_calls"]:
            if call["function"]["name"] == "run_python":
                if call["id"] in calls:
                    raise ValueError("Repeated Python call identity requires reconciliation.")
                # A v2 turn keeps each call's settled fields in its own row; a
                # call with no row keeps the bare metadata so verification
                # rejects it instead of reading a sibling's outcome.
                calls[call["id"]] = (call, rows.get(call["id"], metadata))
    if not paths and not calls:
        return
    used = set()
    for path in paths:
        if path.name.endswith(".decision.json"):
            continue
        record = read_json(path.parent, path.name)
        proposal = record["proposal"]
        identity = record["id"]
        call, metadata = calls.pop(proposal.get("call_id"), (None, None))
        if (
            call is None
            or proposal.get("tool") != "run_python"
            or identity != path.stem
            or action_digest(proposal) != identity
            or proposal["arguments"] != json.loads(call["function"]["arguments"])
            or proposal["context"]["session_id"] != trajectory["task_id"]
            or proposal.get("image_id") != recipe["environment"]["options"].get("python_image")
            or proposal.get("scope") != LIMITS
            or proposal.get("code_sha256")
            != hashlib.sha256(proposal["arguments"]["code"].encode()).hexdigest()
        ):
            raise ValueError("Operation is not a matching canonical Python receipt.")
        decision_name = identity + ".decision.json"
        decision = read_json(path.parent, decision_name)
        used.update({path.name, decision_name})
        if record["state"] == "denied":
            if (
                decision != {"id": identity, "decision": "deny"}
                or metadata.get("tool_error", {}).get("code") != "permission_denied"
                or metadata["tool_error"].get("attempted") is not False
            ):
                raise ValueError("Python denial is not confirmed by canonical evidence.")
            continue
        result = record.get("result", {})
        response = metadata.get("tool_response", {})
        if (
            decision != {"id": identity, "decision": "allow"}
            or record["state"] not in {"completed", "failed"}
            or result.get("container_removed") is not True
            or result.get("image_id") != proposal["image_id"]
            or response.get("tool_id") != "run_python"
            or response.get("call_id") != call["id"]
            or any(
                result.get(key) != response.get(key) for key in ("stdout", "stderr", "exit_code")
            )
            or (record["state"] == "completed") != (result.get("exit_code") == 0)
        ):
            raise ValueError("Python execution or container cleanup is not conclusively settled.")
    for call, metadata in calls.values():
        error = metadata.get("tool_error", {})
        request = metadata.get("tool_request", {})
        if (
            error.get("attempted") is not False
            or error.get("stage") not in {"parse", "schema", "policy"}
            or metadata.get("tool_response")
            or request.get("call_id") != call["id"]
            or request.get("tool_id") != "run_python"
        ):
            raise ValueError("Python call lacks a matching settled receipt.")
    if used != {path.name for path in paths}:
        raise ValueError("Python call or decision lacks a matching settled receipt.")
