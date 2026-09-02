"""Run the official AFlow controller over complete AlphaApollo Workflows."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.applications.optimization.aflow_contracts import (
    WorkflowChange,
    WorkflowSearchRecord,
    WorkflowSearchResult,
)
from alphaapollo.applications.optimization.aflow_runtime import (
    AFlowTrialProjection,
    ApolloWorkflowEvaluationUtils,
    ApolloWorkflowGraphUtils,
)
from alphaapollo.workflows.config import RunConfig, config_digest
from alphaapollo.workflows.resources import validate_composition_config
from alphaloop.optimizers.aflow import (
    AFlowAdapterError,
    BoundedExperienceUtils,
    instantiate_official_optimizer,
    load_upstream_aflow,
)
from alphaloop.text_opt.sampling import MessageLLM


def _run_aflow_search(
    config: RunConfig,
    evaluator: AFlowTrialProjection,
    *,
    aflow_root: str | Path,
    optimizer_llm: MessageLLM,
    workspace: str | Path,
    rounds: int = 8,
    sample: int = 4,
    validation_rounds: int = 1,
    check_convergence: bool = False,
    proposal_attempt_limit: int = 10,
) -> WorkflowSearchResult:
    """Call upstream ``Optimizer.optimize('Graph')`` with Apollo-owned I/O."""

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    for name, value in (
        ("rounds", rounds),
        ("sample", sample),
        ("validation_rounds", validation_rounds),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if not isinstance(check_convergence, bool):
        raise TypeError("check_convergence must be a boolean")
    if isinstance(proposal_attempt_limit, bool) or not isinstance(proposal_attempt_limit, int):
        raise TypeError("proposal_attempt_limit must be an integer")
    if proposal_attempt_limit <= 0:
        raise ValueError("proposal_attempt_limit must be positive")
    if not isinstance(workspace, (str, Path)):
        raise TypeError("workspace must be a path")

    validate_composition_config(config)
    upstream = load_upstream_aflow(aflow_root)
    workspace_path = Path(workspace).expanduser().resolve()
    optimizer = instantiate_official_optimizer(
        upstream,
        optimizer_llm=optimizer_llm,
        workspace=workspace_path,
        dataset="AlphaApollo",
        question_type="code",
        operators=("ApolloWorkflow",),
        sample=sample,
        initial_round=1,
        max_rounds=rounds,
        validation_rounds=validation_rounds,
        check_convergence=check_convergence,
    )
    official_graph_utils = upstream.graph_utils_type(optimizer.root_path)
    graph_utils = ApolloWorkflowGraphUtils(
        optimizer.root_path,
        config,
        official_graph_utils,
    )
    graph_utils.bootstrap(1)
    optimizer.graph_utils = graph_utils
    optimizer.evaluation_utils = ApolloWorkflowEvaluationUtils(evaluator)
    optimizer.experience_utils = BoundedExperienceUtils(
        optimizer.experience_utils,
        proposal_attempt_limit,
    )

    optimizer.optimize("Graph")
    return _load_search_result(graph_utils, config, 1, upstream.source_digest)


def _load_search_result(
    graph_utils: ApolloWorkflowGraphUtils,
    fixture: RunConfig,
    initial_round: int,
    upstream_digest: str,
) -> WorkflowSearchResult:
    workflows_path = graph_utils.workflows_path
    results_path = workflows_path / "results.json"
    try:
        raw_rows = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AFlowAdapterError(f"official AFlow produced no readable results: {exc}") from exc
    if not isinstance(raw_rows, list):
        raise AFlowAdapterError("official AFlow results.json must contain a list")

    rows_by_round: dict[int, list[dict[str, float | str]]] = defaultdict(list)
    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, Mapping):
            raise AFlowAdapterError(f"AFlow result row {index} is not an object")
        try:
            round_index = int(raw["round"])
            score = float(raw["score"])
            avg_cost = float(raw.get("avg_cost", 0.0))
            total_cost = float(raw.get("total_cost", 0.0))
            candidate_id = raw["candidate_id"]
        except (KeyError, TypeError, ValueError) as exc:
            raise AFlowAdapterError(f"AFlow result row {index} is malformed: {exc}") from exc
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise AFlowAdapterError(f"AFlow result row {index} has no trial identity")
        if not all(math.isfinite(value) for value in (score, avg_cost, total_cost)):
            raise AFlowAdapterError(f"AFlow result row {index} contains non-finite evidence")
        rows_by_round[round_index].append(
            {
                "candidate_id": candidate_id,
                "score": score,
                "avg_cost": avg_cost,
                "total_cost": total_cost,
            }
        )
    if initial_round not in rows_by_round:
        raise AFlowAdapterError("official AFlow did not evaluate the incumbent Workflow")

    records: list[WorkflowSearchRecord] = []
    configs: dict[int, RunConfig] = {}
    means: dict[int, float] = {}
    for round_dir in sorted(workflows_path.glob("round_*"), key=_round_number):
        round_index = _round_number(round_dir)
        workflow_path = round_dir / "workflow.json"
        if not workflow_path.is_file():
            error = _read_error(round_dir) or "AFlow round ended without a materialized Workflow"
            records.append(
                WorkflowSearchRecord(
                    round_index=round_index,
                    parent_round=None,
                    parent_digest=None,
                    candidate_digest=None,
                    modification="",
                    change=None,
                    trial_ids=(),
                    scores=(),
                    avg_cost=0.0,
                    total_cost=0.0,
                    accepted=False,
                    error=error,
                )
            )
            continue

        config = graph_utils.load_graph(round_index, workflows_path)
        configs[round_index] = config
        rows = rows_by_round.get(round_index, [])
        scores = tuple(row["score"] for row in rows)
        if not scores:
            error = _read_error(round_dir) or "candidate was materialized but never evaluated"
            records.append(
                WorkflowSearchRecord(
                    round_index=round_index,
                    parent_round=None,
                    parent_digest=None,
                    candidate_digest=config_digest(config),
                    modification=_read_text(round_dir / "modification.txt"),
                    change=_read_change(round_dir / "change.json"),
                    trial_ids=(),
                    scores=(),
                    avg_cost=0.0,
                    total_cost=0.0,
                    accepted=False,
                    error=error,
                )
            )
            continue

        means[round_index] = sum(scores) / len(scores)
        parent_round, parent_digest = _read_parent(round_dir / "parent.json")
        experience = _read_json(round_dir / "experience.json")
        accepted = round_index == initial_round or bool(experience.get("succeed", False))
        records.append(
            WorkflowSearchRecord(
                round_index=round_index,
                parent_round=parent_round,
                parent_digest=parent_digest,
                candidate_digest=config_digest(config),
                modification=_read_text(round_dir / "modification.txt"),
                change=_read_change(round_dir / "change.json"),
                trial_ids=tuple(str(row["candidate_id"]) for row in rows),
                scores=scores,
                avg_cost=sum(row["avg_cost"] for row in rows) / len(rows),
                total_cost=sum(row["total_cost"] for row in rows),
                accepted=accepted,
            )
        )

    if not means:
        raise AFlowAdapterError("official AFlow did not produce any measured Workflow")
    best_round = max(means, key=means.get)
    return WorkflowSearchResult(
        upstream_digest=upstream_digest,
        initial_score=means[initial_round],
        best_score=means[best_round],
        best_config=configs[best_round],
        records=tuple(records),
        workspace=workflows_path,
    )


def _round_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("round_"))
    except ValueError as exc:
        raise AFlowAdapterError(f"invalid AFlow round directory: {path}") from exc


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AFlowAdapterError(f"could not read AFlow evidence {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise AFlowAdapterError(f"AFlow evidence {path} must be an object")
    return dict(raw)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _read_parent(path: Path) -> tuple[int | None, str | None]:
    raw = _read_json(path)
    if not raw:
        return None, None
    round_value = raw.get("round")
    digest = raw.get("digest")
    return (
        int(round_value) if isinstance(round_value, int) else None,
        digest if isinstance(digest, str) else None,
    )


def _read_change(path: Path) -> WorkflowChange | None:
    raw = _read_json(path)
    if not raw:
        return None
    kind = raw.get("kind")
    paths = raw.get("paths")
    if not isinstance(kind, str) or not isinstance(paths, list):
        raise AFlowAdapterError(f"invalid Workflow change evidence: {path}")
    return WorkflowChange(kind=kind, paths=tuple(paths))  # type: ignore[arg-type]


def _read_error(directory: Path) -> str | None:
    for name in ("error.json", "evaluation-error.json"):
        raw = _read_json(directory / name)
        error = raw.get("error")
        if isinstance(error, str):
            return error
    return None


__all__ = []
