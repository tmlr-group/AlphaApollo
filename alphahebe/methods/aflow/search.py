"""Run the official AFlow controller over provider-owned serialized artifacts."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar

from alphahebe.artifacts import ArtifactMutation
from alphahebe.methods.aflow.contracts import (
    AFlowArtifactAdapter,
    AFlowSearchRecord,
    AFlowSearchResult,
)
from alphahebe.methods.aflow.runtime import (
    AFlowGraphUtils,
    AFlowTrialProjection,
    AFlowTrialUtils,
)
from alphahebe.methods.aflow.upstream import (
    AFlowAdapterError,
    BoundedExperienceUtils,
    instantiate_official_optimizer,
    load_upstream_aflow,
    run_official_optimizer,
)
from alphahebe.search.sampling import MessageLLM

CandidateT = TypeVar("CandidateT")
_ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def run_aflow_search(
    config: CandidateT,
    evaluator: AFlowTrialProjection[CandidateT],
    *,
    artifact_adapter: AFlowArtifactAdapter[CandidateT],
    aflow_root: str | Path,
    optimizer_llm: MessageLLM,
    workspace: str | Path,
    rounds: int = 8,
    sample: int = 4,
    validation_rounds: int = 1,
    check_convergence: bool = False,
    proposal_attempt_limit: int = 10,
) -> AFlowSearchResult[CandidateT]:
    """Call upstream ``Optimizer.optimize('Graph')`` through one artifact adapter."""

    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    artifact_adapter.validate_artifact(config)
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
    artifact_name = artifact_adapter.artifact_name
    if not isinstance(artifact_name, str):
        raise TypeError("artifact_adapter.artifact_name must be a string")
    if not _ARTIFACT_NAME.fullmatch(artifact_name):
        raise ValueError("artifact_adapter.artifact_name must be a safe path component")

    upstream = load_upstream_aflow(aflow_root)
    workspace_path = Path(workspace).expanduser().resolve()
    optimizer = instantiate_official_optimizer(
        upstream,
        optimizer_llm=optimizer_llm,
        workspace=workspace_path,
        dataset=artifact_name,
        question_type="code",
        operators=(artifact_adapter.operator_name,),
        sample=sample,
        initial_round=1,
        max_rounds=rounds,
        validation_rounds=validation_rounds,
        check_convergence=check_convergence,
    )
    official_graph_utils = upstream.graph_utils_type(optimizer.root_path)
    graph_utils = AFlowGraphUtils(
        optimizer.root_path,
        config,
        official_graph_utils,
        artifact_adapter,
    )
    graph_utils.bootstrap(1)
    optimizer.graph_utils = graph_utils
    optimizer.evaluation_utils = AFlowTrialUtils(evaluator)
    optimizer.experience_utils = BoundedExperienceUtils(
        optimizer.experience_utils,
        proposal_attempt_limit,
    )

    run_official_optimizer(upstream, optimizer, "Graph")
    return _load_search_result(graph_utils, artifact_adapter, 1, upstream.source_digest)


def _load_search_result(
    graph_utils: AFlowGraphUtils[CandidateT],
    artifact_adapter: AFlowArtifactAdapter[CandidateT],
    initial_round: int,
    upstream_digest: str,
) -> AFlowSearchResult[CandidateT]:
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
            round_index = _positive_round(raw["round"], where=f"result row {index}")
            score = _finite_number(raw["score"], where=f"result row {index} score")
            avg_cost = _finite_number(
                raw.get("avg_cost", 0.0), where=f"result row {index} avg_cost"
            )
            total_cost = _finite_number(
                raw.get("total_cost", 0.0), where=f"result row {index} total_cost"
            )
            candidate_id = raw["candidate_id"]
        except (KeyError, TypeError, ValueError) as exc:
            raise AFlowAdapterError(f"AFlow result row {index} is malformed: {exc}") from exc
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise AFlowAdapterError(f"AFlow result row {index} has no trial identity")
        if avg_cost < 0 or total_cost < 0:
            raise AFlowAdapterError(f"AFlow result row {index} contains negative cost evidence")
        rows_by_round[round_index].append(
            {
                "candidate_id": candidate_id,
                "score": score,
                "avg_cost": avg_cost,
                "total_cost": total_cost,
            }
        )
    if initial_round not in rows_by_round:
        raise AFlowAdapterError("official AFlow did not evaluate the incumbent artifact")

    records: list[AFlowSearchRecord] = []
    candidates: dict[int, CandidateT] = {}
    means: dict[int, float] = {}
    for round_dir in sorted(workflows_path.glob("round_*"), key=_round_number):
        round_index = _round_number(round_dir)
        artifact_path = round_dir / "artifact.txt"
        if not artifact_path.is_file():
            error = _read_error(round_dir) or "AFlow round ended without a materialized artifact"
            records.append(
                AFlowSearchRecord(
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

        candidate = graph_utils.load_graph(round_index, workflows_path)
        candidates[round_index] = candidate
        rows = rows_by_round.get(round_index, [])
        scores = tuple(row["score"] for row in rows)
        if not scores:
            error = _read_error(round_dir) or "candidate was materialized but never evaluated"
            records.append(
                AFlowSearchRecord(
                    round_index=round_index,
                    parent_round=None,
                    parent_digest=None,
                    candidate_digest=artifact_adapter.artifact_digest(candidate),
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
        succeed = experience.get("succeed", False)
        if not isinstance(succeed, bool):
            raise AFlowAdapterError(
                f"AFlow experience {round_dir / 'experience.json'} has non-boolean succeed"
            )
        accepted = round_index == initial_round or succeed
        records.append(
            AFlowSearchRecord(
                round_index=round_index,
                parent_round=parent_round,
                parent_digest=parent_digest,
                candidate_digest=artifact_adapter.artifact_digest(candidate),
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
        raise AFlowAdapterError("official AFlow did not produce any measured artifact")
    best_round = max(means, key=means.get)
    return AFlowSearchResult(
        upstream_digest=upstream_digest,
        initial_score=means[initial_round],
        best_score=means[best_round],
        best_candidate=candidates[best_round],
        records=tuple(records),
        workspace=workflows_path,
    )


def _round_number(path: Path) -> int:
    try:
        return _positive_round(
            int(path.name.removeprefix("round_")),
            where=f"round directory {path}",
        )
    except (TypeError, ValueError) as exc:
        raise AFlowAdapterError(f"invalid AFlow round directory: {path}") from exc


def _positive_round(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{where} must contain a positive integer round")
    return value


def _finite_number(value: object, *, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{where} must be finite")
    return normalized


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
    if round_value is not None:
        try:
            round_value = _positive_round(round_value, where=f"parent evidence {path}")
        except (TypeError, ValueError) as exc:
            raise AFlowAdapterError(str(exc)) from exc
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        raise AFlowAdapterError(f"parent evidence {path} has an invalid digest")
    return round_value, digest


def _read_change(path: Path) -> ArtifactMutation | None:
    raw = _read_json(path)
    if not raw:
        return None
    kind = raw.get("kind")
    paths = raw.get("paths")
    if not isinstance(kind, str) or not isinstance(paths, list):
        raise AFlowAdapterError(f"invalid artifact change evidence: {path}")
    return ArtifactMutation(kind=kind, paths=tuple(paths))  # type: ignore[arg-type]


def _read_error(directory: Path) -> str | None:
    for name in ("error.json", "evaluation-error.json"):
        raw = _read_json(directory / name)
        error = raw.get("error")
        if isinstance(error, str):
            return error
    return None


__all__ = ["run_aflow_search"]
