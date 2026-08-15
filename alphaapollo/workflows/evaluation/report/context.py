# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Read the experiment identity a report has to carry.

A report is only comparable to another run if it records what produced it: which
solver and verifier, at what sampling settings, over how many rounds, from which
revision of this code. Pulling that out of a validated config is report input,
not command-line parsing, so it lives beside the report rather than in the CLI.
"""

from __future__ import annotations

import subprocess
from typing import Any

__all__ = ["decoding_summary", "git_sha", "model_label", "resource_summary"]


def resource_summary(config) -> tuple[dict[str, Any], dict[str, Any], str]:
    roles = {role.id: role for role in config.run.workflow.roles}
    agent_targets = [
        roles[step.role].target for step in config.run.workflow.steps if step.kind == "agent"
    ]
    solver_target = agent_targets[0]
    solver_options = dict(config.run.runtimes[solver_target].options)

    verifier_steps = [step for step in config.run.workflow.steps if step.kind == "verifier"]
    if not verifier_steps:
        return solver_options, {}, "none"
    verifier_target = roles[verifier_steps[0].role].target
    verifier_resource = config.run.verifiers[verifier_target]
    if verifier_resource.type == "lean4":
        image = dict(verifier_resource.options).get("image", "alphaapollo-lean:v4.24.0")
        return solver_options, {}, f"lean4:{image}"
    runtime_target = dict(verifier_resource.options)["runtime"]
    verifier_options = dict(config.run.runtimes[runtime_target].options)
    return solver_options, verifier_options, str(verifier_options.get("model", runtime_target))


def _verifier_kind(config) -> str:
    roles = {role.id: role for role in config.run.workflow.roles}
    for step in config.run.workflow.steps:
        if step.kind == "verifier":
            return config.run.verifiers[roles[step.role].target].type
    return "none"


def _max_rounds(config) -> int:
    transition_retries = [
        transition.max_iterations
        for transition in config.run.workflow.transitions
        if transition.condition == "not_passed" and transition.max_iterations is not None
    ]
    return 1 + max(transition_retries, default=0)


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def model_label(solver_options: dict[str, Any], verifier_label: str) -> str:
    """The one-line "what ran" string stored on the report."""

    return f"solver={solver_options.get('model', 'unknown')},verifier={verifier_label}"


def decoding_summary(
    config: Any,
    solver_options: dict[str, Any],
    verifier_options: dict[str, Any],
) -> dict[str, Any]:
    """Sampling settings that must match for two runs to be comparable."""

    solver_sampling = solver_options.get("sampling", {})
    verifier_sampling = verifier_options.get("sampling", {})
    return {
        "temperature": solver_sampling.get("temperature"),
        "solver_max_tokens": solver_sampling.get("max_tokens"),
        "verifier_max_tokens": verifier_sampling.get("max_tokens"),
        "verifier_kind": _verifier_kind(config),
        "max_rounds": _max_rounds(config),
        "solver_max_turns": solver_options.get("max_turns"),
        "verifier_max_turns": verifier_options.get("max_turns"),
    }
