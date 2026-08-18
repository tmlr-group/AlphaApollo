# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The environment-graded grader id.

Robotics rows (and any environment-backed task) are not scored by comparing
strings: the execution backend's success predicate decides the outcome at
rollout time. Rows from such preparers carry
``grader_id="environment_success"`` so the id resolves everywhere a
prepared dataset is read — but routing one into the offline scorer is a
category error, so ``grade`` fails with that exact explanation instead of
silently comparing the placeholder answer.
"""

from __future__ import annotations

from alphaapollo.common.grader.base import Verdict

__all__ = ["EnvironmentSuccessGrader"]


class EnvironmentSuccessGrader:
    """Resolves the id; refuses offline grading with an actionable message."""

    grader_id = "environment_success"

    def extract(self, text: str | None) -> str | None:
        # There is no answer text to extract: the environment is the oracle.
        return None

    def grade(self, candidate: str | None, gold: str | None) -> Verdict:
        raise ValueError(
            "grader 'environment_success' is graded by the execution backend's "
            "success predicate at rollout time, not by the offline scorer; route "
            "these rows through the robotics environment instead"
        )
