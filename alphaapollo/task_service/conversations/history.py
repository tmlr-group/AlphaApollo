"""Canonical completed task history and exact reuse validation."""

import json
from types import SimpleNamespace

from alphaapollo.task_service.storage import read_json, read_records
from alphaapollo.task_service.tasks.recovery import binding, digest
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.setup.environment import _generation_response_message


def completed_history(folder):
    """Read exact model context, never the lossy GUI display projection."""
    try:
        task = read_json(folder, "task.json")
        stored = read_json(folder, "request.json")
        rows = read_records(folder / "run", "trajectories.jsonl")
        if task["status"] != "completed" or len(rows) != 1:
            raise ValueError("Choose a completed answer boundary.")
        result = rows[0]
        turn = result["turns"][-1]
        response = turn["generation_response"]
        request = turn["generation_request"]
        transition = turn["environment_transition"]
        step = stored["recipe"]["workflow"]["steps"][0]["id"]
        expected = f"{folder.name}:branch-0:{step}:iteration-1"
        if (
            result.get("agent_trajectory_schema_version") != 1
            or result["task_id"] != expected
            or result.get("output_truncated") is not False
            or task["config_digest"] != config_digest(parse_run_config(stored["recipe"]))
            or request["request_id"] != f"{expected}:{turn['index']}"
            or response["request_id"] != request["request_id"]
            or response["group_id"] != request["group_id"]
            or response["sample_id"] != request["sample_id"]
            or result["final_text"] != response["content"]
            or response["tool_calls"]
            or response.get("finish_reason") != "stop"
            or not response.get("content")
            or transition["done"] is not True
            or transition["response_format_valid"] is not True
            or transition["env_action_valid"] is not True
            or result["termination_reason"] != "final"
        ):
            raise ValueError("Boundary is incomplete or requires operation reconciliation.")
        from alphaapollo.task_service.conversations.evidence import validate_operations

        validate_operations(folder, result, stored["recipe"])
        messages = request["messages"] + [_generation_response_message(SimpleNamespace(**response))]
        if not messages or any(
            not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant", "tool"}
            for m in messages
        ):
            raise ValueError("Canonical conversation messages are malformed.")
        return {"task_id": folder.name, "sha256": digest(result), "messages": messages}
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, UnicodeError) as exc:
        raise ValueError(
            "Canonical conversation evidence is malformed; preserved unchanged."
        ) from exc


def validate_history(state, source, recipe, transition=None, *, setup_transition=None):
    record = completed_history(state / source["task_id"])
    old = read_json(state / source["task_id"], "request.json")
    if record["sha256"] != source["sha256"]:
        raise ValueError("Committed history changed; follow-up refused.")
    if setup_transition is not None:
        from alphaapollo.task_service.conversations.transitions import validate_setup

        if transition is not None:
            raise ValueError("Apply setup and permission changes at separate completed boundaries.")
        validate_setup(state, setup_transition, source, recipe)
        return record["messages"]
    if transition is not None:
        from alphaapollo.task_service.tasks.capabilities import validate_transition

        validate_transition(state, transition, source, recipe)
        # This explicit permission transition replaces only the system policy.
        # Prior user/tool/assistant evidence is copied, never executed again.
        messages = record["messages"]
        if not messages or messages[0] != {
            "role": "system",
            "content": old["recipe"]["workflow"]["roles"][0]["system_prompt"],
        }:
            raise ValueError("Historical system policy does not match its recorded recipe.")
        return [
            {"role": "system", "content": recipe["workflow"]["roles"][0]["system_prompt"]},
            *messages[1:],
        ]
    if old.get("conversation", {}).get("binding") != binding(recipe, ""):
        raise ValueError(
            "Application or setup changed. Use 'Use current setup' in Chat details for a "
            "verified relocation/upgrade, or start a new chat if model or policy changed."
        )
    return record["messages"]


def bound_history(messages, prompt):
    # A storage/input bound, not a tokenizer estimate. Backend context limits
    # still apply. Task 25 owns selection/summarization; never silently trim.
    candidate = [*messages, {"role": "user", "content": prompt}]
    if len(candidate) > 16 or len(json.dumps(candidate, ensure_ascii=False).encode()) > 6000:
        raise ValueError(
            "Conversation exceeds 16 messages or 6,000 UTF-8 bytes; start a new conversation."
        )
