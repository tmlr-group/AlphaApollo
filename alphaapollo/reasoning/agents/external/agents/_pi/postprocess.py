# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audit artifact capture and post-run extension verification for Pi invocations."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _COMPACTION_FAILURE_PREFIX,
    _COMPACTION_RETRY_PREFIX,
    _COMPACTION_USAGE_PREFIX,
    _CONTEXT_BUDGET_PREFIX,
    _CONVERSATION_HEADER_PREFIX,
    _IDLE_LIMIT_PREFIX,
    _SAMPLING_APPLIED_PREFIX,
    _SAMPLING_FAILURE_PREFIX,
    _STARTUP_STDERR_LIMIT,
    _TURN_BUDGET_PREFIX,
    CONVERSATION_HEADER,
    _private_audit_root,
    _request_options_failure,
)
from alphaapollo.reasoning.agents.external.agents._pi.events import _aggregate_usage
from alphaapollo.reasoning.agents.external.agents._pi.stream import (
    _image_isolation_failure_reason,
    _image_isolation_stderr_reason,
    _initial_observation_extension_failed,
    _verify_configured_default_identity,
)
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome


def create_audit_capture(audit_directory: Path, task: AgentTask, run_id: str) -> Path:
    """Create a private per-run audit directory and record the task envelope."""
    root = _private_audit_root(audit_directory)
    audit = Path(tempfile.mkdtemp(prefix="pi-", dir=root))
    descriptor = os.open(audit / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    with (audit / "task.json").open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(
            {
                "task_id": task.task_id,
                "system": task.system,
                "prompt": task.prompt,
                "pi_run_id": run_id,
            },
            stream,
        )
    return audit


def write_audit_run_artifacts(audit: Path, run: Any) -> None:
    """Persist native stdout, stderr, and process exit metadata into the audit capture."""
    # Keep the complete native stream before projection removes pixels
    # and run_cli output is released. Incremental extension events survive
    # even if an outer process deadline prevents this final capture.
    for name, content in (
        ("native-session.jsonl", run.stdout),
        ("native-session.stderr", run.stderr),
    ):
        with (audit / name).open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(content)
    with (audit / "process.json").open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(
            {
                "returncode": run.returncode,
                "timed_out": run.timed_out,
                "cancelled": run.cancelled,
                "cleanup_incomplete": run.cleanup_incomplete,
            },
            stream,
        )


def check_initial_content_startup_failure(consumed_initial_content: bool | None, run: Any) -> None:
    """Raise when Pi exited/timed out/cancelled before consuming a staged sidecar."""
    if consumed_initial_content is not False or not (
        run.cancelled or run.timed_out or run.returncode != 0
    ):
        return
    if run.cancelled:
        process_failure = "pi process was cancelled"
    elif run.timed_out:
        process_failure = "pi process timed out"
    else:
        process_failure = f"pi process exited with code {run.returncode}"
    stderr = run.stderr[-_STARTUP_STDERR_LIMIT:].strip()
    detail = f": {stderr}" if stderr else ""
    raise RuntimeError(
        f"{process_failure} before the extension consumed the initial "
        f"multimodal observation{detail}"
    )


def _unacknowledged(message: str, run: Any) -> RuntimeError:
    """Name a CLI that failed before writing any event (e.g. a missing node)."""
    if run.returncode != 0 and not run.stdout.strip():
        stderr = run.stderr[-_STARTUP_STDERR_LIMIT:].strip()
        message += f"; pi process exited with code {run.returncode} before any output"
        message += f": {stderr}" if stderr else ""
    return RuntimeError(message)


def attach_conversation_header_metadata(
    outcome: ExternalRunOutcome, stderr: str, routing_id: str
) -> ExternalRunOutcome:
    """Record how many requests acknowledged sending the conversation routing header."""
    # ``requests`` counts the model requests the extension acknowledged
    # sending the header with; 0 means none carried it.
    return replace(
        outcome,
        provider_metadata={
            **outcome.provider_metadata,
            "conversation_header": {
                "name": CONVERSATION_HEADER,
                "id": routing_id,
                "requests": sum(
                    line.startswith(_CONVERSATION_HEADER_PREFIX) for line in stderr.splitlines()
                ),
            },
        },
    )


def attach_audit_metadata(outcome: ExternalRunOutcome, audit: Path, run: Any) -> ExternalRunOutcome:
    """Verify audit acknowledgement and hash every captured audit artifact."""
    if not (audit / "events.jsonl").stat().st_size and not (
        run.timed_out or run.cancelled or run.returncode != 0
    ):
        raise RuntimeError("pi extension did not acknowledge audit_directory")
    files = {}
    for path in audit.iterdir():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        files[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return replace(
        outcome,
        provider_metadata={
            **outcome.provider_metadata,
            "audit_directory": str(audit),
            "audit_files": files,
        },
    )


def apply_context_budget_metadata(
    outcome: ExternalRunOutcome,
    *,
    stderr: str,
    run: Any,
    context_limit: int | None,
    compaction: Mapping[str, Any] | None,
    tokenize_timeout_ms: int | None,
    audit_enabled: bool,
) -> ExternalRunOutcome:
    """Validate context-budget acknowledgements and request-options failures."""
    budgets = []
    for line in stderr.splitlines():
        if (
            line.startswith(_SAMPLING_FAILURE_PREFIX)
            and (context_limit is not None or audit_enabled)
            and not (run.timed_out or run.cancelled)
        ):
            raise _request_options_failure(
                line.removeprefix(_SAMPLING_FAILURE_PREFIX),
                context_limit=context_limit,
                compaction=compaction,
            )
        if line.startswith(_CONTEXT_BUDGET_PREFIX):
            budget = json.loads(line.removeprefix(_CONTEXT_BUDGET_PREFIX))
            if not _is_valid_context_budget(
                budget,
                context_limit=context_limit,
                tokenize_timeout_ms=tokenize_timeout_ms,
            ):
                raise RuntimeError("pi context budget acknowledgement does not match configuration")
            budgets.append(budget)
    if context_limit is None:
        return outcome
    if not budgets and not (run.timed_out or run.cancelled):
        raise _unacknowledged("pi extension did not acknowledge context_limit", run)
    # Requests whose prompt was estimated because /tokenize kept failing
    # (each budget says so); recorded only when there were any.
    fallbacks = sum(1 for budget in budgets if budget.get("tokenize_fallback") is True)
    return replace(
        outcome,
        provider_metadata={
            **outcome.provider_metadata,
            "context_limit": context_limit,
            "context_budgets": budgets,
            **({"context_tokenize_fallbacks": fallbacks} if fallbacks else {}),
        },
    )


def _is_valid_context_budget(
    budget: Any,
    *,
    context_limit: int | None,
    tokenize_timeout_ms: int | None,
) -> bool:
    if (
        not isinstance(budget, dict)
        or context_limit is None
        or budget.get("context_limit") != context_limit
        or type(budget.get("prompt_tokens")) is not int
        or not 1 <= budget["prompt_tokens"] < context_limit
        or type(budget.get("max_tokens")) is not int
        or not 1 <= budget["max_tokens"] <= context_limit - budget["prompt_tokens"]
        or budget.get("kind") not in {"generation", "compaction"}
        or (
            budget["kind"] == "generation"
            and budget["max_tokens"] != context_limit - budget["prompt_tokens"]
        )
    ):
        return False
    if tokenize_timeout_ms is not None and (
        type(budget.get("tokenize_timeout_ms")) is not int
        or budget["tokenize_timeout_ms"] != tokenize_timeout_ms
        or type(budget.get("tokenize_elapsed_ms")) is not int
        or budget["tokenize_elapsed_ms"] < 0
    ):
        return False
    return True


def apply_compaction_and_idle_metadata(
    outcome: ExternalRunOutcome,
    *,
    stderr: str,
    run: Any,
    compaction: Mapping[str, Any],
) -> ExternalRunOutcome:
    """Fold compaction usage/retries/failures and deliberate idle stops into the outcome."""
    compaction_requests = []
    compaction_retries = []
    compaction_failure = None
    for line in stderr.splitlines():
        if line.startswith(_COMPACTION_USAGE_PREFIX):
            compaction_requests.append(json.loads(line.removeprefix(_COMPACTION_USAGE_PREFIX)))
        elif line.startswith(_COMPACTION_RETRY_PREFIX):
            compaction_retries.append(json.loads(line.removeprefix(_COMPACTION_RETRY_PREFIX)))
        elif line.startswith(_COMPACTION_FAILURE_PREFIX):
            compaction_failure = line.removeprefix(_COMPACTION_FAILURE_PREFIX)
    if compaction_requests or compaction_failure:
        outcome = replace(
            outcome,
            usage=_aggregate_usage(
                [
                    *outcome.provider_metadata.get("usage_by_message", ()),
                    *(request.get("usage") for request in compaction_requests),
                ]
            ),
            termination_reason="external_error"
            if compaction_failure
            else outcome.termination_reason,
            provider_metadata={
                **outcome.provider_metadata,
                "compaction_requests": compaction_requests,
                **({"compaction_retries": compaction_retries} if compaction_retries else {}),
                **({"compaction_error": compaction_failure} if compaction_failure else {}),
            },
        )
    if (
        outcome.termination_reason == "external_error"
        and outcome.provider_metadata.get("assistant_stop_reason") == "error"
        and "aborted" in str(outcome.provider_metadata.get("provider_error", "")).lower()
        and any(line.startswith(_IDLE_LIMIT_PREFIX) for line in stderr.splitlines())
        and not (run.timed_out or run.cancelled)
    ):
        # The harness stopped an agent that kept calling tools without acting. That
        # is the agent's own outcome, not a provider fault: end it like a final reply.
        outcome = replace(
            outcome,
            termination_reason="final",
            provider_metadata={**outcome.provider_metadata, "harness_stop": "idle_limit"},
        )
    return replace(
        outcome,
        provider_metadata={**outcome.provider_metadata, "compaction_settings": compaction},
    )


def apply_sampling_metadata(
    outcome: ExternalRunOutcome,
    *,
    stderr: str,
    run: Any,
    sampling: Mapping[str, int | float | bool],
) -> ExternalRunOutcome:
    """Verify explicit sampling acknowledgements and attach sampling metadata."""
    applied = 0
    for line in stderr.splitlines():
        if line.startswith(_SAMPLING_FAILURE_PREFIX):
            raise RuntimeError("pi sampling failed: " + line.removeprefix(_SAMPLING_FAILURE_PREFIX))
        if line.startswith(_SAMPLING_APPLIED_PREFIX):
            if json.loads(line.removeprefix(_SAMPLING_APPLIED_PREFIX)) != sampling:
                raise RuntimeError("pi sampling acknowledgement does not match configuration")
            applied += 1
    # Interruption can stop Pi before its first request reaches the extension.
    if not applied and not (run.timed_out or run.cancelled):
        raise _unacknowledged("pi extension did not acknowledge explicit sampling", run)
    if any(
        error.get("event") == "before_provider_request"
        for error in outcome.provider_metadata.get("extension_errors", ())
    ):
        raise RuntimeError("pi provider request extension failed with explicit sampling")
    return replace(
        outcome,
        provider_metadata={
            **outcome.provider_metadata,
            "sampling": dict(sampling),
            "sampling_applied_requests": applied,
        },
    )


def verify_post_run_guards(
    outcome: ExternalRunOutcome,
    *,
    stderr: str,
    configured_default: bool,
    initial_content_path: Path | None,
    consumed_initial_content: bool | None,
) -> ExternalRunOutcome:
    """Check configured-default identity, image isolation, and initial-observation delivery."""
    if configured_default:
        outcome = _verify_configured_default_identity(outcome)
    image_isolation_failure = _image_isolation_failure_reason(
        outcome.provider_metadata
    ) or _image_isolation_stderr_reason(stderr)
    if image_isolation_failure is not None:
        raise RuntimeError("pi extension image isolation failed: " + image_isolation_failure)
    if initial_content_path is not None and _initial_observation_extension_failed(
        outcome.provider_metadata
    ):
        extension_error = outcome.provider_metadata.get("extension_error")
        detail = (
            f": {extension_error.strip()}"
            if isinstance(extension_error, str) and extension_error.strip()
            else ""
        )
        raise RuntimeError(
            f"pi extension failed while attaching the initial multimodal observation{detail}"
        )
    if consumed_initial_content is False:
        raise RuntimeError("pi extension did not consume the initial multimodal observation")
    return outcome


def apply_turn_budget_metadata(
    finalized: ExternalRunOutcome,
    *,
    stderr: str,
    run: Any,
    max_turns: int | None,
) -> ExternalRunOutcome:
    """Validate and apply the extension's per-invocation turn-budget record."""
    if max_turns is None or run.timed_out or run.cancelled or run.returncode != 0:
        return finalized
    budgets = [
        json.loads(line.removeprefix(_TURN_BUDGET_PREFIX))
        for line in stderr.splitlines()
        if line.startswith(_TURN_BUDGET_PREFIX)
    ]
    if not budgets:
        raise RuntimeError("Pi extension did not acknowledge max_turns")
    (budget,) = budgets
    if (
        not isinstance(budget, dict)
        or budget.get("max_turns") != max_turns
        or type(budget.get("turns")) is not int
        or not 0 <= budget["turns"] <= max_turns
        or type(budget.get("stopped")) is not bool
        or (budget["stopped"] and budget["turns"] != max_turns)
    ):
        raise RuntimeError("Pi extension reported an invalid turn budget")
    metadata = {**finalized.provider_metadata, "turn_budget": budget}
    # Pi may emit one zero-usage assistant error when the last tool turn
    # aborts the pending follow-up before its provider request is sent.
    budget_abort = metadata.get("provider_error") == "This operation was aborted"
    stopped = (
        budget["stopped"]
        and not run.cleanup_incomplete
        and not metadata.get("extension_errors")
        and (finalized.termination_reason == "final" or budget_abort)
    )
    if stopped and budget_abort:
        metadata["turn_budget_abort"] = metadata.pop("provider_error")
    return replace(
        finalized,
        termination_reason="truncated" if stopped else finalized.termination_reason,
        provider_metadata=metadata,
    )
