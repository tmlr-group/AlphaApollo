"""Validation: the checks a task must pass before it is allowed to be written.

The fourth stage of ``acquire → decode → benchmark adaptation → validate → persist``.
Split by what is being checked: ``records`` for structure and leakage, ``answers`` for
whether a declared answer type is gradable in its declared space.
"""

from __future__ import annotations

from alphaapollo.data_preprocess.validate.answers import (
    ANSWER_SPACE_KINDS,
    ANSWER_TYPES,
    check_answer_space,
    check_answer_type,
)
from alphaapollo.data_preprocess.validate.records import (
    ValidationIssue,
    has_errors,
    validate_dataset_dir,
    validate_tasks,
)

__all__ = [
    "ANSWER_SPACE_KINDS",
    "ANSWER_TYPES",
    "ValidationIssue",
    "check_answer_space",
    "check_answer_type",
    "has_errors",
    "validate_dataset_dir",
    "validate_tasks",
]
