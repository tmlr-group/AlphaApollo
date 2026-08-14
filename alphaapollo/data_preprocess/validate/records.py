"""Build-time validation: malformed, duplicate, leaking, non-serializable.

Everything the online path assumes about a dataset is asserted here, offline, where a
failure costs a rebuild instead of a wasted evaluation batch.

The leak check is intentionally split. *Structural* leakage — an unexpected key in the
public face, or a public value equal to the answer — is an error, because it is precise.
*Textual* leakage — the answer appearing as a standalone number inside the statement —
is only a warning, because three-digit AIME answers collide with ordinary problem text
often enough that erroring would train people to pass ``--no-validate``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.data_preprocess.identity import sha256_hex, task_uid
from alphaapollo.data_preprocess.persist.store import (
    MANIFEST_FILE,
    PRIVATE_FILE,
    PUBLIC_FILE,
    dataset_dir,
)
from alphaapollo.data_preprocess.records import (
    PRIVATE_FIELDS,
    PUBLIC_FIELDS,
    PreparedTask,
    private_row,
    public_row,
)
from alphaapollo.data_preprocess.validate.answers import check_answer_space, check_answer_type

__all__ = ["ValidationIssue", "has_errors", "validate_dataset_dir", "validate_tasks"]


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    level: str  # "error" | "warning"
    kind: str  # "malformed" | "duplicate" | "leaking" | "non_serializable"
    task_uid: str | None
    message: str

    def __str__(self) -> str:
        where = self.task_uid or "-"
        return f"[{self.level}] {self.kind} {where}: {self.message}"


def has_errors(issues: Sequence[ValidationIssue]) -> bool:
    return any(issue.level == "error" for issue in issues)


def _leaks_as_token(answer: str, text: str) -> bool:
    """Whole-token match. ``2.`` at the end of a sentence counts; ``2.5`` does not."""

    pattern = rf"(?<![\w.]){re.escape(answer)}(?!\.?\d)(?!\w)"
    return bool(re.search(pattern, text))


def _public_strings(row: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, str]]:
    """Every string a consumer could put in front of a model, with its path."""

    for key, value in row.items():
        path = f"{prefix}{key}"
        if isinstance(value, str):
            yield path, value
        elif isinstance(value, Mapping):
            yield from _public_strings(value, f"{path}.")
        elif isinstance(value, list | tuple):
            for index, item in enumerate(value):
                if isinstance(item, str):
                    yield f"{path}[{index}]", item
                elif isinstance(item, Mapping):
                    yield from _public_strings(item, f"{path}[{index}].")


def _serializable(row: dict[str, Any]) -> str | None:
    try:
        encoded = json.dumps(row, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        return str(exc)
    if json.loads(encoded) != row:
        return "record does not round-trip through JSON"
    return None


def validate_tasks(tasks: Sequence[PreparedTask]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen_uid: dict[str, str] = {}
    seen_raw: dict[str, str] = {}

    for task in tasks:
        uid = task.identity.task_uid
        pub = public_row(task)
        priv = private_row(task)

        # --- malformed ---
        if not task.public.statement.strip():
            issues.append(ValidationIssue("error", "malformed", uid, "empty statement"))
        if not task.private.answer.strip():
            issues.append(ValidationIssue("error", "malformed", uid, "empty answer"))
        if not task.grading.grader_id:
            issues.append(ValidationIssue("error", "malformed", uid, "missing grader_id"))
        space_error = check_answer_space(task.private.answer, task.grading.answer_space)
        if space_error:
            issues.append(ValidationIssue("error", "malformed", uid, space_error))
        type_error = check_answer_type(task.private.answer_type, task.grading.answer_space)
        if type_error:
            issues.append(ValidationIssue("error", "malformed", uid, type_error))
        expected_uid = task_uid(task.identity.source_id, task.identity.source_record_id)
        if uid != expected_uid:
            issues.append(
                ValidationIssue("error", "malformed", uid, f"task_uid should be {expected_uid}")
            )

        # --- duplicate ---
        if uid in seen_uid:
            issues.append(
                ValidationIssue("error", "duplicate", uid, f"task_uid repeats {seen_uid[uid]}")
            )
        seen_uid[uid] = task.identity.source_record_id
        digest = task.lineage.raw_digest
        if digest in seen_raw and seen_raw[digest] != task.identity.source_record_id:
            issues.append(
                ValidationIssue(
                    "error",
                    "duplicate",
                    uid,
                    f"identical raw content as record {seen_raw[digest]!r}",
                )
            )
        seen_raw.setdefault(digest, task.identity.source_record_id)

        # --- leaking ---
        unexpected = set(pub) - PUBLIC_FIELDS
        if unexpected:
            issues.append(
                ValidationIssue(
                    "error", "leaking", uid, f"public row has unlisted keys {sorted(unexpected)}"
                )
            )
        unexpected_private = set(priv) - PRIVATE_FIELDS
        if unexpected_private:
            issues.append(
                ValidationIssue(
                    "error",
                    "malformed",
                    uid,
                    f"private row has unlisted keys {sorted(unexpected_private)}",
                )
            )
        answer = task.private.answer.strip()
        # Every model-visible string, not just `statement`: `prompt` and `constraints`
        # reach a prompt just as directly, and a nested value is still published.
        for key, value in _public_strings(pub):
            if value.strip() == answer:
                issues.append(
                    ValidationIssue(
                        "error", "leaking", uid, f"public field {key!r} equals the answer"
                    )
                )
            elif answer and _leaks_as_token(answer, value):
                issues.append(
                    ValidationIssue(
                        "warning",
                        "leaking",
                        uid,
                        f"answer {answer!r} occurs verbatim in public field {key!r}",
                    )
                )
        solution = task.private.reference_solution.strip()
        if solution:
            for key, value in _public_strings(pub):
                if solution in value:
                    issues.append(
                        ValidationIssue(
                            "error", "leaking", uid, f"public field {key!r} carries the solution"
                        )
                    )

        # --- non-serializable ---
        for name, row in (("public", pub), ("private", priv)):
            error = _serializable(row)
            if error:
                issues.append(
                    ValidationIssue("error", "non_serializable", uid, f"{name} row: {error}")
                )

    return issues


def validate_dataset_dir(
    source_id: str, version: str | None = None, root: Path | None = None
) -> list[ValidationIssue]:
    """Check a written directory: manifest digests, counts, and cross-file uid agreement."""

    target = dataset_dir(source_id, version, root)
    issues: list[ValidationIssue] = []
    manifest = json.loads((target / MANIFEST_FILE).read_text("utf-8"))

    for filename, expected in manifest["files"].items():
        actual = sha256_hex((target / filename).read_text("utf-8"))
        if actual != expected:
            issues.append(
                ValidationIssue(
                    "error", "malformed", None, f"{filename} digest does not match manifest"
                )
            )

    def uids(filename: str) -> list[str]:
        lines = (target / filename).read_text("utf-8").splitlines()
        return [json.loads(line)["task_uid"] for line in lines if line.strip()]

    public_uids, private_uids = uids(PUBLIC_FILE), uids(PRIVATE_FILE)
    if set(public_uids) != set(private_uids):
        missing = sorted(set(public_uids) ^ set(private_uids))
        issues.append(
            ValidationIssue(
                "error", "malformed", None, f"public/private uid sets differ: {missing}"
            )
        )
    if len(public_uids) != manifest["counts"]["total"]:
        issues.append(
            ValidationIssue("error", "malformed", None, "record count does not match manifest")
        )
    return issues
