"""Explicit reuse of settled history after application or storage relocation.

This grants no tools and changes no model, decoding or workflow policy. Exact
historical bindings remain intact; the user's action pins a new setup once.
"""

import copy

from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.capabilities import normalized
from alphaapollo.task_service.tasks.recovery import binding, digest


def portable(recipe):
    value = copy.deepcopy(normalized(recipe))
    value["dataset"].pop("path", None)
    value["dataset"].pop("task_payload_path", None)
    value["environment"]["options"].pop("workspace_root", None)
    local = value["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"]
    local.pop("artifact_path", None)
    local.pop("server_manifest", None)
    return value


def validate_setup(state, transition, source, recipe):
    from alphaapollo.task_service.conversations.history import completed_history

    if (
        not isinstance(transition, dict)
        or transition.get("version") != 1
        or transition.get("source") != source
    ):
        raise ValueError("Setup transition does not match this completed history boundary.")
    history = completed_history(state / source["task_id"])
    old = read_json(state / source["task_id"], "request.json")
    prior = old.get("conversation", {}).get("binding")
    current = binding(recipe, "")
    if (
        history["sha256"] != source["sha256"]
        or not prior
        or transition.get("source_request_sha256") != digest(old)
        or transition.get("from_binding") != prior
        or transition.get("to_binding") != current
        or prior.get("effective_recipe_sha256") != digest(normalized(old["recipe"]))
        or portable(old["recipe"]) != portable(recipe)
        or prior.get("artifact_sha256") != current["artifact_sha256"]
        or prior.get("workspace", {}).get("files") != current["workspace"]["files"]
        or prior.get("workspace", {}).get("files")
        != old["recipe"]["environment"]["options"]["files"]
    ):
        raise ValueError(
            "Setup transition changed model, policy, workspace files or pinned evidence; "
            "start a new chat."
        )


def make_setup(state, source, recipe):
    old = read_json(state / source["task_id"], "request.json")
    result = {
        "version": 1,
        "source": source,
        "source_request_sha256": digest(old),
        "from_binding": old.get("conversation", {}).get("binding"),
        "to_binding": binding(recipe, ""),
    }
    validate_setup(state, result, source, recipe)
    return result
