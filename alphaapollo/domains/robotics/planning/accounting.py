"""Validate optional execution facts independently of the benchmark verdict.

Only the final persisted retry is covered. Environment transition projections
are deliberately ignored: the Agent ledger is the authoritative occurrence set.
The pipeline validates the execution graph, reconciles actions and service receipts,
then projects metrics. Evidence without an execution graph keeps controller counts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.planning.manifests import EpisodeEvidenceRejection

_METRICS = {
    "driver_invocations": "invocations",
    "environment_invocations": "invocations",
    "normalized_requests": "requests",
    "handler_entries": "entries",
    "provider_invocations": "invocations",
    "policy_client_invocations": "invocations",
    "model_inferences": "inferences",
    "agent_turns": "turns",
    "native_action_attempts": "attempts",
    "backend_entries": "entries",
    "confirmed_policy_steps": "native_steps",
    "confirmed_settling_steps": "native_steps",
}


def _metric(value: int | None, name: str, coverage: str, reason: str | None = None) -> dict:
    return {"value": value, "unit": _METRICS[name], "coverage": coverage, "reason": reason}


def project_robotics_accounting(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """An accounting rejection cannot modify or invalidate a controller outcome."""
    result = {
        "schema_version": 1,
        "scope": "final_persisted_retry",
        "status": "available",
        "metrics": {},
        "rejection": None,
    }
    try:
        result["metrics"] = _project(evidence)
    except (TypeError, KeyError, ValueError, AttributeError) as error:
        if not isinstance(error, _Rejected):
            error = _Rejected("invalid_accounting_shape", "$.execution")
        result["status"] = "rejected"
        result["rejection"] = {"code": error.rejection.code, "path": error.rejection.path}
        result["metrics"] = {
            name: _metric(None, name, "unavailable", "accounting_rejected") for name in _METRICS
        }
    return result


class _Rejected(ValueError):
    def __init__(self, code: str, path: str) -> None:
        self.rejection = EpisodeEvidenceRejection(code, path)


def _require(condition: bool, code: str, path: str) -> None:
    if not condition:
        raise _Rejected(code, path)


def _valid_duration(seconds: Any) -> bool:
    try:
        return type(seconds) in {int, float} and math.isfinite(seconds) and seconds >= 0
    except OverflowError:
        return False


@dataclass(frozen=True)
class _InteractionFacts:
    environment_count: int
    request_count: int
    environment_turns: int
    handler_parents: frozenset[str]
    decision_only: bool
    agent_turns: int | None
    agent_turns_complete: bool


@dataclass(frozen=True)
class _ExecutionGraph:
    occurrences: Mapping[str, Mapping[str, Any]]
    journal_complete: bool
    interactions: _InteractionFacts


@dataclass(frozen=True)
class _ActionFacts:
    native_attempts: int
    backend_entries: int
    pending_phases: frozenset[str]


def _project(evidence: Mapping[str, Any]) -> dict:
    drivers = evidence["driver_attempts"]
    attempts = evidence["action_attempts"]
    execution = evidence.get("execution")
    # Controller counts are validated before the graph and are the whole result without one.
    metrics = _controller_metrics(drivers, attempts)
    if not isinstance(execution, Mapping) or execution.get("schema_version") != 2:
        return metrics
    graph = _collect_execution_graph(execution, drivers)
    actions = _validate_action_ledger(attempts, graph)
    service_receipts = _count_service_receipts(graph.occurrences)
    return _project_execution_metrics(metrics, graph, actions, service_receipts)


def _controller_metrics(
    drivers: list[Mapping[str, Any]], attempts: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Keep controller counts available even when the optional extension is absent."""
    metrics = {
        name: _metric(None, name, "unavailable", "boundary_not_observed") for name in _METRICS
    }
    for name, count in (
        ("driver_invocations", len(drivers)),
        ("native_action_attempts", len(attempts)),
    ):
        metrics[name] = _metric(count, name, "complete")
    for phase in ("policy", "settling"):
        rows = [a for a in attempts if a["phase"] == phase]
        unknown = any(a["steps_after"] is None for a in rows)
        name = f"confirmed_{phase}_steps"
        metrics[name] = _metric(
            sum(a["consumed"] for a in rows),
            name,
            "partial" if unknown else "complete",
            "unknown_progress" if unknown else None,
        )
    return metrics


_OCCURRENCE_KINDS = frozenset(
    {
        "handler",
        "capability_check",
        "provider",
        "adapter",
        "policy_client",
        "native_action",
        "native_dispatch_refusal",
        "public_action",
    }
)
_ALLOWED_PARENT_KINDS = {
    "capability_check": frozenset({"root"}),
    "handler": frozenset({"root"}),
    "provider": frozenset({"handler"}),
    "adapter": frozenset({"provider", "root"}),
    "policy_client": frozenset({"adapter", "provider"}),
    "native_action": frozenset({"handler", "public_action", "root"}),
    "native_dispatch_refusal": frozenset({"handler", "public_action", "root"}),
    "public_action": frozenset({"handler"}),
}


def _collect_environment_ledger(
    ledger: Any,
    *,
    root: str,
    environments: set[str],
    requests: set[str],
    roots: set[str],
    handler_parents: set[str],
) -> tuple[int, tuple[Any, str]]:
    _require(
        isinstance(ledger, Mapping) and ledger.get("schema_version") == 1,
        "unsupported_environment_schema",
        "$.driver_attempts",
    )
    env_id = ledger.get("environment_execution_id")
    _require(
        isinstance(env_id, str)
        and env_id not in environments
        and ledger.get("episode_execution_id") == root,
        "environment_identity_mismatch",
        "$.driver_attempts",
    )
    environments.add(env_id)
    roots.add(env_id)
    env_turns = ledger.get("turns")
    _require(isinstance(env_turns, list), "invalid_turns", "$.driver_attempts")
    turns_count = 0
    sequence = 0
    for turn_index, turn in enumerate(env_turns, 1):
        _require(
            isinstance(turn, Mapping)
            and type(turn.get("environment_turn")) is int
            and turn["environment_turn"] == turn_index,
            "invalid_turn_order",
            "$.driver_attempts",
        )
        _require(
            turn.get("normalization") in {"unavailable", "request", "prose", "malformed", "error"}
            and turn.get("completion") in {"pending", "returned", "failed", "raised"},
            "invalid_turn_state",
            "$.driver_attempts",
        )
        turns_count += 1
        if turn.get("normalization") != "request":
            continue
        sequence += 1
        request_id = turn.get("request_id")
        _require(
            request_id == f"{env_id}/request/{sequence}"
            and turn.get("request_sequence") == sequence
            and request_id not in requests,
            "duplicate_or_invalid_request",
            "$.driver_attempts",
        )
        requests.add(request_id)
        roots.add(request_id)
        if turn.get("disposition") in {"dispatch_entered", "dispatch_returned"}:
            handler_parents.add(request_id)
    return turns_count, (ledger.get("boundaries"), env_id)


def _collect_execution_graph(
    execution: Mapping[str, Any], drivers: list[Mapping[str, Any]]
) -> _ExecutionGraph:
    root = execution.get("episode_execution_id")
    _require(isinstance(root, str) and bool(root), "invalid_execution", "$.execution")
    _require(
        type(execution.get("retry_ordinal")) is int and execution["retry_ordinal"] >= 0,
        "invalid_retry",
        "$.execution.retry_ordinal",
    )
    roots = {root}
    journals = [(execution.get("boundaries"), root)]
    environments: set[str] = set()
    requests: set[str] = set()
    turns_count = 0
    mode = (execution.get("boundaries") or {}).get("metadata", {}).get("driver_mode")
    interactive = mode == "interactive"
    handler_parents: set[str] = set()
    runtime_turns = 0
    runtime_coverage = True
    runtime_observed = False
    for index, driver in enumerate(drivers):
        driver_id = f"{root}/driver/{index}"
        _require(
            driver.get("execution") == {"episode_execution_id": root, "driver_call_id": driver_id},
            "driver_identity_mismatch",
            f"$.driver_attempts[{index}].execution",
        )
        roots.add(driver_id)
        decision = driver.get("decision") or {}
        detail = decision.get("evidence", {})
        interactive |= detail.get("execution_mode") == "interactive"
        if detail.get("execution_mode") == "interactive":
            trajectory = detail.get("agent", {}).get("trajectory")
            if isinstance(trajectory, Mapping) and isinstance(trajectory.get("turns"), list):
                _require(
                    all(
                        isinstance(turn, Mapping)
                        and isinstance(turn.get("generation_response"), Mapping)
                        for turn in trajectory["turns"]
                    ),
                    "invalid_agent_trajectory",
                    "$.driver_attempts",
                )
                runtime_turns += len(trajectory["turns"])
                runtime_observed = True
                runtime_coverage &= driver.get("error") is None
            else:
                runtime_coverage = False
        ledger = detail.get("agent", {}).get("robotics_execution")
        if ledger is None:
            continue
        ledger_turns, journal_entry = _collect_environment_ledger(
            ledger,
            root=root,
            environments=environments,
            requests=requests,
            roots=roots,
            handler_parents=handler_parents,
        )
        turns_count += ledger_turns
        journals.append(journal_entry)
    occurrences, journal_complete = _validate_occurrences(journals, root, roots, handler_parents)
    interactions = _InteractionFacts(
        environment_count=len(environments),
        request_count=len(requests),
        environment_turns=turns_count,
        handler_parents=frozenset(handler_parents),
        decision_only=mode == "decision" and not interactive,
        agent_turns=runtime_turns if runtime_observed else None,
        agent_turns_complete=runtime_coverage,
    )
    return _ExecutionGraph(occurrences, journal_complete, interactions)


def _validate_occurrence_row(
    row: Any,
    *,
    owner: str,
    index: int,
    occurrences: Mapping[str, Mapping[str, Any]],
    root: str,
    handler_parents: set[str],
) -> tuple[str, Mapping[str, Any]]:
    path = f"$.boundaries[{owner}].occurrences[{index - 1}]"
    _require(isinstance(row, Mapping), "invalid_occurrence", path)
    identity = row.get("id")
    _require(
        identity == f"{owner}/occurrence/{index}" and identity not in occurrences,
        "duplicate_or_invalid_occurrence",
        path,
    )
    _require(
        row.get("kind") in _OCCURRENCE_KINDS
        and row.get("status") in {"pending", "returned", "raised"}
        and row.get("producer") == "alphaapollo",
        "invalid_boundary",
        path,
    )
    if row["kind"] == "handler":
        _require(row.get("parent_id") in handler_parents, "handler_without_dispatch", path)
    if row["kind"] == "capability_check":
        _require(
            type(row.get("compatible")) is bool
            and (
                row.get("boundary") == "pre_handler"
                and row.get("parent_id") in handler_parents
                or row.get("boundary") == "pre_driver"
                and row.get("parent_id") == root
            ),
            "invalid_capability_check",
            path,
        )
        if row["status"] != "pending" and not row["compatible"]:
            _require(
                isinstance(row.get("code"), str) and bool(row["code"]),
                "missing_capability_refusal",
                path,
            )
    seconds = row.get("local_wall_seconds")
    _require(seconds is None or _valid_duration(seconds), "invalid_duration", path)
    # Early guarded controllers finished the same refusal as a native_action.
    # A controller-side protocol failure never entered the backend.
    if (
        row["kind"] == "native_action"
        and row.get("phase") == "policy"
        and row.get("failure_stage") == "pre_dispatch"
        and row.get("backend_entered") is True
        and row["status"] == "raised"
    ):
        row = {**row, "kind": "native_dispatch_refusal"}
    if row["kind"] == "native_dispatch_refusal":
        _require(
            row["status"] == "raised"
            and row.get("failure_stage") == "pre_dispatch"
            and row.get("phase") == "policy"
            and type(row.get("phase_index")) is int
            and row["phase_index"] >= 0
            and row.get("backend_entered") is True
            and type(row.get("steps_before")) is int
            and row["steps_before"] >= 0
            and type(row.get("steps_after")) is int
            and row["steps_after"] == row["steps_before"],
            "invalid_dispatch_refusal",
            path,
        )
    elif row["kind"] != "native_action":
        _require((row["status"] == "pending") == (seconds is None), "invalid_lifecycle", path)
    return identity, row


def _validate_occurrence_parents(
    occurrences: Mapping[str, Mapping[str, Any]],
    roots: set[str],
) -> None:
    # Parent chains may cross Environment/controller journals, but never executions.
    for identity, row in occurrences.items():
        seen = {identity}
        parent = row.get("parent_id")
        while parent not in roots:
            _require(
                isinstance(parent, str) and parent in occurrences and parent not in seen,
                "invalid_parent",
                f"$.occurrences[{identity}].parent_id",
            )
            seen.add(parent)
            parent = occurrences[parent].get("parent_id")
    for identity, row in occurrences.items():
        parent = row["parent_id"]
        parent_kind = occurrences[parent]["kind"] if parent in occurrences else "root"
        _require(
            parent_kind in _ALLOWED_PARENT_KINDS[row["kind"]],
            "wrong_parent_boundary",
            f"$.occurrences[{identity}]",
        )


def _validate_occurrences(
    journals: list[tuple[Any, str]],
    root: str,
    roots: set[str],
    handler_parents: set[str],
) -> tuple[dict[str, Mapping[str, Any]], bool]:
    occurrences: dict[str, Mapping[str, Any]] = {}
    journal_complete = True
    for journal, owner in journals:
        if not journal:
            journal_complete = False
            continue
        _require(
            isinstance(journal, Mapping)
            and journal.get("schema_version") == 1
            and journal.get("execution_id") == owner
            and journal.get("producer") == "alphaapollo"
            and isinstance(journal.get("occurrences"), list),
            "invalid_boundaries",
            "$.execution.boundaries",
        )
        for index, row in enumerate(journal["occurrences"], 1):
            identity, validated = _validate_occurrence_row(
                row,
                owner=owner,
                index=index,
                occurrences=occurrences,
                root=root,
                handler_parents=handler_parents,
            )
            occurrences[identity] = validated
    _validate_occurrence_parents(occurrences, roots)
    return occurrences, journal_complete


def _validate_action_ledger(
    attempts: list[Mapping[str, Any]], graph: _ExecutionGraph
) -> _ActionFacts:
    occurrences = graph.occurrences
    journal_complete = graph.journal_complete
    native = [r for r in occurrences.values() if r["kind"] == "native_action"]
    native_keys = set()
    completed = {(r["phase"], r["phase_index"]): r for r in attempts}
    _require(len(completed) == len(attempts), "duplicate_action_range", "$.action_attempts")
    for row in native:
        key = (row.get("phase"), row.get("phase_index"))
        _require(
            key[0] in {"policy", "settling"}
            and type(key[1]) is int
            and key[1] >= 0
            and key not in native_keys,
            "invalid_action_range",
            "$.occurrences",
        )
        native_keys.add(key)
        _require(
            type(row.get("backend_entered")) is bool
            and type(row.get("steps_before")) is int
            and row["steps_before"] >= 0
            and (
                row.get("steps_after") is None
                or (type(row["steps_after"]) is int and row["steps_after"] >= row["steps_before"])
            ),
            "invalid_action_progress",
            "$.occurrences",
        )
        if row["status"] != "pending":
            stored = completed.get(key)
            _require(
                stored is not None
                and all(
                    row.get(k) == stored.get(k)
                    for k in ("steps_before", "steps_after", "backend_entered")
                ),
                "action_ledger_mismatch",
                "$.occurrences",
            )
        else:
            _require(
                key not in completed and row["steps_after"] is None,
                "pending_action_mismatch",
                "$.occurrences",
            )
        ref = row.get("inference")
        if ref is not None:
            _require(
                isinstance(ref, Mapping) and ref.get("occurrence_id") in occurrences,
                "invalid_inference_parent",
                "$.occurrences",
            )
            inference = occurrences[ref["occurrence_id"]]
            exposed_count = (
                inference.get("output", {}).get("actions_count", 0)
                if inference["kind"] == "adapter"
                else inference.get("exposed_action_count", 0)
            )
            _require(
                inference["kind"] in {"adapter", "provider", "policy_client"}
                and inference["status"] == "returned"
                and ref["occurrence_id"].startswith(str(ref.get("execution_id")) + "/occurrence/")
                and type(row.get("chunk_index")) is int
                and type(exposed_count) is int
                and 0 <= row["chunk_index"] < exposed_count,
                "invalid_chunk_range",
                "$.occurrences",
            )
    _require(
        not journal_complete or set(completed).issubset(native_keys),
        "missing_action_boundary",
        "$.execution.boundaries",
    )
    return _ActionFacts(
        native_attempts=len(native),
        backend_entries=sum(row["backend_entered"] for row in native),
        pending_phases=frozenset(row["phase"] for row in native if row["status"] == "pending"),
    )


def _count_service_receipts(occurrences: Mapping[str, Mapping[str, Any]]) -> int:
    """Count only validated, unique service claims; never infer remote model calls."""
    receipts = set()
    client_rows = [
        row for row in occurrences.values() if row["kind"] in {"policy_client", "provider"}
    ]
    for row in client_rows:
        receipt = row.get("service_receipt")
        if receipt is None:
            continue
        _require(
            isinstance(receipt, Mapping)
            and receipt.get("schema_version") == 1
            and isinstance(receipt.get("id"), str)
            and bool(receipt["id"])
            and receipt.get("status") == "returned"
            and (receipt.get("producer"), receipt.get("boundary"))
            in {
                ("alphaapollo.openpi", "server_policy_infer"),
                ("alphaapollo.sam3", "model_forward"),
            }
            and _valid_duration(receipt.get("reported_wall_seconds")),
            "invalid_service_receipt",
            "$.occurrences.service_receipt",
        )
        key = (receipt["producer"], receipt["id"])
        _require(key not in receipts, "duplicate_service_receipt", "$.occurrences.service_receipt")
        receipts.add(key)
    return len(receipts)


def _project_execution_metrics(
    metrics: dict[str, Any], graph: _ExecutionGraph, actions: _ActionFacts, service_receipts: int
) -> dict[str, Any]:
    """Render validated facts without performing more evidence validation."""
    occurrences = graph.occurrences
    journal_complete = graph.journal_complete
    interactions = graph.interactions
    metrics["native_action_attempts"] = _metric(
        actions.native_attempts,
        "native_action_attempts",
        "complete" if journal_complete else "partial",
    )
    metrics["backend_entries"] = _metric(
        actions.backend_entries,
        "backend_entries",
        "complete" if journal_complete else "partial",
    )
    for phase in ("policy", "settling"):
        if phase in actions.pending_phases:
            metrics[f"confirmed_{phase}_steps"]["coverage"] = "partial"
            metrics[f"confirmed_{phase}_steps"]["reason"] = "pending_backend"
    for name, kind in (
        ("handler_entries", "handler"),
        ("provider_invocations", "provider"),
        ("policy_client_invocations", "policy_client"),
    ):
        metrics[name] = _metric(
            sum(r["kind"] == kind for r in occurrences.values()),
            name,
            "complete" if kind == "handler" and journal_complete else "partial",
            None if kind == "handler" else "instrumented_local_boundaries_only",
        )
    if interactions.environment_count:
        environment_coverage = "complete"
    elif interactions.decision_only:
        environment_coverage = "not_applicable"
    else:
        environment_coverage = "unavailable"
    for name, count in (
        ("environment_invocations", interactions.environment_turns),
        ("normalized_requests", interactions.request_count),
    ):
        metrics[name] = _metric(
            count if interactions.environment_count else None,
            name,
            environment_coverage,
        )
    if interactions.decision_only:
        metrics["agent_turns"] = _metric(None, "agent_turns", "not_applicable")
    elif interactions.agent_turns is not None:
        metrics["agent_turns"] = _metric(
            interactions.agent_turns,
            "agent_turns",
            "complete" if interactions.agent_turns_complete else "partial",
            "shared_runtime_AgentTurn_records_not_remote_model_calls",
        )
    if service_receipts:
        metrics["model_inferences"] = _metric(
            service_receipts, "model_inferences", "partial", "service_reported_completions_only"
        )
    adapters = [row for row in occurrences.values() if row["kind"] == "adapter"]
    if not adapters and not any(row["kind"] == "policy_client" for row in occurrences.values()):
        metrics["policy_client_invocations"] = _metric(
            None, "policy_client_invocations", "unavailable", "adapter_boundary_not_observed"
        )
    preflight_refusals = {
        row["parent_id"]
        for row in occurrences.values()
        if row["kind"] == "capability_check"
        and row.get("boundary") == "pre_handler"
        and row.get("compatible") is False
        and row["status"] != "pending"
    }
    if len(interactions.handler_parents - preflight_refusals) != sum(
        row["kind"] == "handler" for row in occurrences.values()
    ):
        metrics["handler_entries"]["coverage"] = "partial"
        metrics["handler_entries"]["reason"] = "uninstrumented_or_pending_dispatch"
    return metrics
