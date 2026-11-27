"""Operator-registered Python capability and explicit historical transition pins."""

import copy

from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.recovery import binding, digest, supports_boundary
from alphaapollo.tool_execution.sandbox.approved_python import validate_image

PYTHON_INSTRUCTIONS = (
    " When the user asks to run Python or code, call run_python with the complete source, "
    "including code from earlier messages. The user must approve each exact program. "
    "Use calculate only for arithmetic requests that do not ask to execute code. "
    "Report the observed stdout, stderr and exit status. Never claim execution before "
    "a successful tool response. Denial means nothing ran; do not retry a denied program."
)


def python_recipe(source, image):
    validate_image(image)
    if not supports_boundary(source):
        raise ValueError("Python can extend only a registered single-solver read-only chat.")
    recipe = copy.deepcopy(source)
    recipe["environment"]["type"] = "local_python"
    recipe["environment"]["options"]["python_image"] = image
    recipe["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"]["mode"] = (
        "approved_python"
    )
    role = recipe["workflow"]["roles"][0]
    role["tools"] = [*role["tools"], "run_python"]
    role["system_prompt"] += PYTHON_INSTRUCTIONS
    return recipe


def normalized(recipe):
    raw = copy.deepcopy(recipe)
    raw["output"].pop("directory", None)
    raw["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"].pop(
        "dispatch_deadline", None
    )
    return raw


def validate_transition(state, transition, source, recipe):
    """Permit only this recorded read-to-Python delta, never a general drift bypass."""
    if (
        not isinstance(transition, dict)
        or transition.get("version") != 1
        or transition.get("source") != source
    ):
        raise ValueError("Python transition does not match this history boundary.")
    old = read_json(state / source["task_id"], "request.json")
    prior = old.get("conversation", {}).get("binding")
    current = binding(recipe, "")
    if (
        not prior
        or transition.get("source_request_sha256") != digest(old)
        or transition.get("from_binding") != prior
        or transition.get("to_binding") != current
        or prior.get("effective_recipe_sha256") != digest(normalized(old["recipe"]))
        or normalized(
            python_recipe(old["recipe"], recipe["environment"]["options"]["python_image"])
        )
        != normalized(recipe)
        or any(
            prior.get(key) != current[key]
            for key in ("workspace", "artifact_sha256", "server_manifest_sha256")
        )
    ):
        raise ValueError("Python transition identity changed; review the registered configuration.")


def make_transition(state, source, recipe):
    old = read_json(state / source["task_id"], "request.json")
    result = {
        "version": 1,
        "source": source,
        "source_request_sha256": digest(old),
        "from_binding": old.get("conversation", {}).get("binding"),
        "to_binding": binding(recipe, ""),
    }
    validate_transition(state, result, source, recipe)
    return result
