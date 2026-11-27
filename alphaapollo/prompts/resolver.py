"""Load role templates and domain instructions from packaged prompt resources."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import cache
from importlib import resources
from typing import Any

import yaml

try:
    from importlib.resources.abc import Traversable
except ModuleNotFoundError:  # Python 3.10 keeps this protocol in importlib.abc.
    from importlib.abc import Traversable

from alphaapollo.prompts.config import PromptConfigError, PromptSpec

__all__ = ["load_prompt_bundle", "prompt_resource", "resolve_prompt"]

_PROMPT_REF = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+\Z")

# Keep published IDs stable for existing configs, recordings and memory digests.
_ROLE_RESOURCES = {
    "roles.bash_finalizer": "resources.roles.bash_finalizer",
    "roles.bash_problem_analyst": "resources.roles.bash_problem_analyst",
    "roles.bash_proposer": "resources.roles.bash_proposer",
    "roles.bash_reviser": "resources.roles.bash_reviser",
    "roles.ensemble_finalizer": "resources.roles.ensemble_finalizer",
    "roles.ensemble_proposer": "resources.roles.ensemble_proposer",
    "roles.ensemble_reviser": "resources.roles.ensemble_reviser",
    "roles.finalizer": "resources.roles.finalizer",
    "roles.model_default": "resources.roles.model_default",
    "roles.problem_analyst": "resources.roles.problem_analyst",
    "roles.proposer": "resources.roles.proposer",
    "roles.python_code_finalizer": "resources.roles.python_code_finalizer",
    "roles.python_code_problem_analyst": "resources.roles.python_code_problem_analyst",
    "roles.python_code_proposer": "resources.roles.python_code_proposer",
    "roles.python_code_reviser": "resources.roles.python_code_reviser",
    "roles.reviser": "resources.roles.reviser",
    "roles.robotics_c2": "resources.roles.robotics_c2",
    "roles.verifier": "resources.roles.verifier",
}


def _validate_ref(prompt_ref: str) -> None:
    if not isinstance(prompt_ref, str) or not _PROMPT_REF.fullmatch(prompt_ref):
        raise PromptConfigError("prompt_ref must be a dotted path using lowercase identifiers")


def prompt_resource(prompt_ref: str, *, suffix: str = ".yaml") -> Traversable:
    """Locate one packaged resource by its dotted path below ``prompts``."""

    _validate_ref(prompt_ref)
    if suffix not in {".yaml", ".txt", ".md"}:
        raise PromptConfigError("prompt resource suffix must be .yaml, .txt, or .md")
    resource_ref = _ROLE_RESOURCES.get(prompt_ref, prompt_ref)
    *parents, name = resource_ref.split(".")
    resource = resources.files("alphaapollo.prompts").joinpath(*parents, name + suffix)
    if not resource.is_file():
        raise PromptConfigError(f"unknown prompt_ref {prompt_ref!r}")
    return resource


def load_prompt_bundle(prompt_ref: str) -> dict[str, Any]:
    """Read current domain-owned instructions into an independent mapping.

    Domain consumers validate their fields. Complete role templates retain the
    stricter ``PromptSpec`` schema through ``resolve_prompt``.
    """

    _validate_ref(prompt_ref)
    return _load_prompt_bundle(prompt_ref)


def resolve_prompt(prompt_ref: str) -> PromptSpec:
    """Load one immutable, strictly validated role template by dotted reference."""

    _validate_ref(prompt_ref)
    return _resolve_prompt(prompt_ref)


@cache
def _resolve_prompt(prompt_ref: str) -> PromptSpec:
    return PromptSpec.from_mapping(prompt_ref, _load_prompt_bundle(prompt_ref))


def _load_prompt_bundle(prompt_ref: str) -> dict[str, Any]:
    resource = prompt_resource(prompt_ref)
    try:
        text = resource.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise PromptConfigError(f"unknown prompt_ref {prompt_ref!r}") from exc
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PromptConfigError(f"could not parse prompt {prompt_ref!r}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise PromptConfigError(f"prompt {prompt_ref!r} root must be a mapping")
    if any(not isinstance(key, str) or not key for key in raw):
        raise PromptConfigError(f"prompt {prompt_ref!r} keys must be non-empty strings")
    return dict(raw)
