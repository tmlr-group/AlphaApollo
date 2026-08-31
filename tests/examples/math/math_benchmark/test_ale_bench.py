"""Contract tests for the task-owned ALE-Bench adapter."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
import zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.workflows.records import WorkflowInput
from examples.math.ale_bench.problem import (
    ALE_BENCH_CODE_LANGUAGE,
    ALE_BENCH_SOURCE_REVISION,
    ALE_BENCH_TASK_IDS,
    AleBenchDataError,
    load_catalog,
    load_tasks,
    workflow_input,
)
from examples.math.ale_bench.verifier import AleBenchVerifier, create_verifier

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "ale_bench"
STATEMENTS = {
    "ahc017": "Place one non-overlapping rectangle around every requested point.",
    "ahc039": "Select profitable oil fields under the task constraints.",
}


class FakeAleSession:
    """Small local stand-in for the official session boundary."""

    def __init__(
        self,
        result: dict[str, Any],
        *,
        task_id: str = "ahc017",
        score_direction: str = "minimize",
        statement: str | None = None,
        rank: int = 17,
        performance: int = 1842,
    ) -> None:
        self.problem = SimpleNamespace(
            metadata=SimpleNamespace(problem_id=task_id, score_type=score_direction),
            statement=STATEMENTS[task_id] if statement is None else statement,
        )
        self.result = result
        self.rank = rank
        self.performance = performance
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.closed = False

    def public_eval(self, code: str, **options: Any) -> dict[str, Any]:
        self.calls.append(("public", code, options))
        return self.result

    def private_eval(self, code: str, **options: Any) -> tuple[dict[str, Any], int, int]:
        self.calls.append(("private", code, options))
        return self.result, self.rank, self.performance

    def close(self) -> None:
        self.closed = True


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_ROOT / name).read_text(encoding="utf-8"))


def _task_input(
    task_id: str = "ahc017",
    *,
    score_direction: str = "minimize",
    statement: str | None = None,
) -> WorkflowInput:
    return workflow_input(
        SimpleNamespace(
            metadata=SimpleNamespace(
                problem_id=task_id,
                title=f"Task {task_id}",
                problem_type=SimpleNamespace(value="batch"),
                score_type=SimpleNamespace(value=score_direction),
                contest_url=f"https://atcoder.jp/contests/{task_id}",
            ),
            constraints=SimpleNamespace(time_limit=5.0, memory_limit=1073741824),
            statement=STATEMENTS[task_id] if statement is None else statement,
        ),
        catalog_sha256="a" * 64,
        archive_sha256="b" * 64,
    )


def _request(
    task: WorkflowInput,
    candidate: str = "int main() { return 0; }",
    *,
    request_id: str = "candidate-1",
    metadata: dict[str, Any] | None = None,
) -> VerificationRequest:
    return VerificationRequest(
        request_id=request_id,
        problem=task.problem,
        candidate=candidate,
        candidate_ref=f"agent-{request_id}",
        metadata=dict(task.metadata) if metadata is None else metadata,
    )


def _write_task_archive(
    root: Path,
    *,
    task_id: str = "ahc017",
    score_direction: str = "minimize",
    statement: str | None = None,
) -> None:
    data = {
        "metadata": {
            "problem_id": task_id,
            "title": f"Task {task_id}",
            "problem_type": "batch",
            "score_type": score_direction,
            "contest_url": f"https://atcoder.jp/contests/{task_id}",
        },
        "constraints": {"time_limit": 5.0, "memory_limit": 1073741824},
        "seeds": {"public": [100], "private": [99991]},
        "private_marker": "must-not-enter-workflow-input",
    }
    with zipfile.ZipFile(root / f"{task_id}.zip", "w") as archive:
        # Official ALE-Bench archives use a repeated separator after task_id.
        archive.writestr(f"{task_id}//data.json", json.dumps(data))
        archive.writestr(
            f"{task_id}//statement_en.md",
            STATEMENTS[task_id] if statement is None else statement,
        )


def _write_dataset(root: Path, *tasks: tuple[str, str]) -> None:
    selected = tasks or (("ahc017", "minimize"),)
    catalog = "".join(f"{task_id}\n" for task_id, _ in selected)
    (root / "problem_ids.txt").write_text(catalog, encoding="utf-8")
    (root / "problem_ids_lite.txt").write_text(catalog, encoding="utf-8")
    for task_id, score_direction in selected:
        _write_task_archive(root, task_id=task_id, score_direction=score_direction)


def _verifier(
    sessions: dict[str, FakeAleSession],
    tasks: tuple[WorkflowInput, ...],
    **options: Any,
) -> AleBenchVerifier:
    return AleBenchVerifier(
        task_inputs=tasks,
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: (sessions[task_id], "1.6.1"),
        **options,
    )


def test_audited_catalog_exposes_all_official_task_ids() -> None:
    assert len(ALE_BENCH_TASK_IDS) == 40
    assert ALE_BENCH_TASK_IDS[0] == "ahc001"
    assert "future-contest-2022-qual" in ALE_BENCH_TASK_IDS
    assert ALE_BENCH_TASK_IDS[-1] == "ahc046"


def test_load_tasks_projects_official_archives_to_self_contained_inputs(
    tmp_path: Path,
) -> None:
    (tmp_path / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    statement = f"{STATEMENTS['ahc017']}\n"
    _write_task_archive(tmp_path, statement=statement)

    tasks = load_tasks(tmp_path)

    assert len(tasks) == 1
    task = tasks[0]
    assert isinstance(task, WorkflowInput)
    assert task.input_id == "ahc017"
    assert task.problem.startswith(STATEMENTS["ahc017"])
    assert "complete, self-contained C++20 program" in task.problem
    assert "standard input" in task.problem
    assert task.metadata["benchmark"] == "ale_bench"
    assert task.metadata["task_id"] == "ahc017"
    assert task.metadata["score_direction"] == "minimize"
    assert task.metadata["code_language"] == ALE_BENCH_CODE_LANGUAGE
    assert task.metadata["source_revision"] == ALE_BENCH_SOURCE_REVISION
    assert (
        task.metadata["statement_sha256"] == hashlib.sha256(statement.strip().encode()).hexdigest()
    )
    assert len(task.metadata["catalog_sha256"]) == 64
    assert len(task.metadata["archive_sha256"]) == 64
    public_projection = f"{task.problem}\n{dict(task.metadata)!r}\n{dict(task.task_payload)!r}"
    assert "99991" not in public_projection
    assert "must-not-enter-workflow-input" not in public_projection


def test_workflow_input_accepts_the_official_problem_object_shape() -> None:
    task = _task_input("ahc039", score_direction="maximize")

    assert task.input_id == "ahc039"
    assert task.metadata["problem_type"] == "batch"
    assert task.metadata["score_direction"] == "maximize"
    assert task.metadata["source_revision"] == ALE_BENCH_SOURCE_REVISION


def test_load_tasks_rejects_duplicate_catalog_ids(tmp_path: Path) -> None:
    (tmp_path / "problem_ids.txt").write_text("ahc017\nahc017\n", encoding="utf-8")

    with pytest.raises(AleBenchDataError, match="duplicate task ids"):
        load_tasks(tmp_path)


def test_load_task_rejects_ambiguous_normalized_archive_members(tmp_path: Path) -> None:
    (tmp_path / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "ahc017.zip", "w") as archive:
        archive.writestr("ahc017/data.json", "{}")
        archive.writestr("ahc017//data.json", "{}")
        archive.writestr("ahc017//statement_en.md", STATEMENTS["ahc017"])

    with pytest.raises(AleBenchDataError, match="ambiguous 'data.json' members"):
        load_tasks(tmp_path)


def test_load_task_rejects_archive_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "ahc017.zip", "w") as archive:
        archive.writestr("ahc017/../data.json", "{}")
        archive.writestr("ahc017//statement_en.md", STATEMENTS["ahc017"])

    with pytest.raises(AleBenchDataError, match="unsafe member path"):
        load_tasks(tmp_path)


def test_public_verifier_preserves_official_score_and_candidate_binding() -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))
    verifier = _verifier({"ahc017": session}, (task,))
    request = _request(task, "Here is the solution:\n```cpp\nint main() { return 0; }\n```")

    result = verifier.verify(request)

    assert result.verdict == "pass"
    assert result.candidate == request.candidate
    assert result.candidate_ref == request.candidate_ref
    assert result.details["benchmark"] == "ale_bench"
    assert result.details["task_id"] == "ahc017"
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is True
    assert result.details["raw_score"] == 8451
    assert result.details["score"] == -8451
    assert result.details["score_direction"] == "maximize"
    assert result.details["source_revision"] == ALE_BENCH_SOURCE_REVISION
    assert result.details["dataset_provenance"] == {
        "catalog_sha256": "a" * 64,
        "archive_sha256": "b" * 64,
    }
    metrics = result.details["metrics"]
    assert metrics["judge_result"] == "ACCEPTED"
    assert metrics["absolute_score"] == 8451
    assert metrics["relative_score"] is None
    assert metrics["accepted_case_count"] == 2
    assert session.calls == [
        (
            "public",
            "int main() { return 0; }",
            {
                "code_language": "cpp20",
                "judge_version": "202301",
                "skip_local_visualization": True,
                "reuse_containers": False,
            },
        )
    ]
    assert session.closed is True


def test_private_verifier_uses_leaderboard_performance_as_common_score() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    session = FakeAleSession(
        _fixture("accepted_private.json"),
        task_id="ahc039",
        score_direction="maximize",
        rank=17,
        performance=1842,
    )
    verifier = _verifier(
        {"ahc039": session},
        (task,),
        evaluation_split="private",
        lite_version=False,
        reuse_containers=True,
    )

    result = verifier.verify(_request(task))

    assert result.verdict == "pass"
    assert result.details["raw_score"] == 1842
    assert result.details["score"] == 1842
    assert result.details["score_direction"] == "maximize"
    metrics = result.details["metrics"]
    assert metrics["absolute_score"] == 16300
    assert metrics["absolute_score_direction"] == "maximize"
    assert metrics["relative_score"] == 1950000
    assert metrics["rank"] == 17
    assert metrics["performance"] == 1842
    assert result.details["evaluation_settings"]["split"] == "private"
    assert result.details["evaluation_settings"]["lite_version"] is False
    assert session.closed is True


def test_rejected_submission_has_no_common_score() -> None:
    rejected = deepcopy(_fixture("accepted_public.json"))
    rejected["overall_judge_result"] = "WRONG_ANSWER"
    rejected["overall_absolute_score"] = 0
    rejected["case_results"][0]["judge_result"] = "WRONG_ANSWER"
    rejected["case_results"][0]["absolute_score"] = 0
    task = _task_input()
    session = FakeAleSession(rejected)
    verifier = _verifier({"ahc017": session}, (task,))

    result = verifier.verify(_request(task))

    assert result.verdict == "fail"
    assert result.details["valid"] is False
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] is None
    assert result.details["score"] is None
    assert result.details["metrics"]["absolute_score"] == 0


def test_batch_dispatches_each_task_to_an_ephemeral_session_in_order() -> None:
    first_task = _task_input()
    second_task = _task_input("ahc039", score_direction="maximize")
    sessions = {
        "ahc017": FakeAleSession(_fixture("accepted_public.json")),
        "ahc039": FakeAleSession(
            _fixture("accepted_private.json"),
            task_id="ahc039",
            score_direction="maximize",
        ),
    }
    started: list[str] = []

    def start(task_id: str) -> tuple[FakeAleSession, str]:
        started.append(task_id)
        return sessions[task_id], "1.6.1"

    verifier = AleBenchVerifier(
        task_inputs=(first_task, second_task),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=start,
    )

    results = verifier.verify_batch(
        (
            _request(first_task, request_id="first"),
            _request(second_task, request_id="second"),
        )
    )

    assert [result.request_id for result in results] == ["first", "second"]
    assert [result.details["task_id"] for result in results] == ["ahc017", "ahc039"]
    assert started == ["ahc017", "ahc039"]
    assert all(session.closed for session in sessions.values())


def test_batch_validates_every_request_before_starting_any_session() -> None:
    first_task = _task_input()
    second_task = _task_input("ahc039", score_direction="maximize")
    started: list[str] = []
    verifier = AleBenchVerifier(
        task_inputs=(first_task, second_task),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: started.append(task_id),
    )
    tampered = {**dict(second_task.metadata), "archive_sha256": "c" * 64}

    with pytest.raises(ValueError, match="mismatched archive_sha256"):
        verifier.verify_batch(
            (
                _request(first_task, request_id="first"),
                _request(second_task, request_id="second", metadata=tampered),
            )
        )

    assert started == []


def test_official_dependency_session_and_data_environment_are_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_dataset(tmp_path, ("ahc017", "minimize"), ("ahc039", "maximize"))
    (tmp_path / "problem_ids_lite.txt").write_text("ahc017\n", encoding="utf-8")
    task = load_catalog(tmp_path, catalog_filename="problem_ids_lite.txt")[0]
    session = FakeAleSession(_fixture("accepted_public.json"))
    starts: list[tuple[dict[str, Any], str | None]] = []

    def start(**options: Any) -> FakeAleSession:
        starts.append((options, os.environ.get("ALE_BENCH_DATA")))
        return session

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        types.SimpleNamespace(__version__="1.6.1", start=start),
    )
    monkeypatch.setenv("ALE_BENCH_DATA", "/previous/dataset")
    verifier = create_verifier(
        {
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
            "lite_version": True,
            "num_workers": 3,
        }
    )
    assert starts == []

    result = verifier.verify(_request(task))

    assert starts == [
        (
            {
                "problem_id": "ahc017",
                "lite_version": True,
                "num_workers": 3,
                "run_visualization_server": False,
            },
            str(tmp_path),
        )
    ]
    assert os.environ["ALE_BENCH_DATA"] == "/previous/dataset"
    assert session.closed is True
    assert result.details["toolkit_version"] == "1.6.1"

    full_only_task = load_tasks(tmp_path)[1]
    with pytest.raises(ValueError, match="unknown ALE-Bench task_id 'ahc039'"):
        verifier.verify(_request(full_only_task))
    assert len(starts) == 1


def test_factory_defaults_to_the_full_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_dataset(tmp_path, ("ahc017", "minimize"), ("ahc039", "maximize"))
    (tmp_path / "problem_ids_lite.txt").write_text("ahc017\n", encoding="utf-8")
    tasks = load_tasks(tmp_path)
    sessions = {
        "ahc017": FakeAleSession(_fixture("accepted_public.json")),
        "ahc039": FakeAleSession(
            _fixture("accepted_private.json"),
            task_id="ahc039",
            score_direction="maximize",
        ),
    }
    starts: list[tuple[str, bool]] = []

    def start(**options: Any) -> FakeAleSession:
        task_id = options["problem_id"]
        starts.append((task_id, options["lite_version"]))
        return sessions[task_id]

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        types.SimpleNamespace(__version__="1.6.1", start=start),
    )
    verifier = create_verifier(
        {
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    results = verifier.verify_batch(tuple(_request(task) for task in tasks))

    assert [result.details["task_id"] for result in results] == ["ahc017", "ahc039"]
    assert starts == [("ahc017", False), ("ahc039", False)]
    assert all(session.closed for session in sessions.values())


def test_judge_dataset_mismatch_fails_and_closes_session() -> None:
    task = _task_input()
    session = FakeAleSession(
        _fixture("accepted_public.json"),
        statement="A different task statement.",
    )
    verifier = _verifier({"ahc017": session}, (task,))

    with pytest.raises(RuntimeError, match="judge data does not match"):
        verifier.verify(_request(task))

    assert session.closed is True


def test_factory_rejects_unknown_config_and_unaudited_revision(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    base = {
        "data_dir": str(tmp_path),
        "source_revision": ALE_BENCH_SOURCE_REVISION,
    }

    with pytest.raises(ValueError, match="unknown keys"):
        create_verifier({**base, "task_id": "ahc017"})
    with pytest.raises(ValueError, match="audited ALE-Bench revision"):
        create_verifier({**base, "source_revision": "moving-main"})


def test_unsupported_toolkit_version_fails_before_session_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    starts: list[dict[str, Any]] = []

    def start(**options: Any) -> FakeAleSession:
        starts.append(options)
        return FakeAleSession(_fixture("accepted_public.json"))

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        types.SimpleNamespace(__version__="1.5.0", start=start),
    )
    monkeypatch.setenv("ALE_BENCH_DATA", "/previous/dataset")
    verifier = create_verifier(
        {
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError) as error:
        verifier.verify(_request(task))

    message = str(error.value)
    assert "expected '1.6.1'" in message
    assert "actual '1.5.0'" in message
    assert "@v1.6.1" in message
    assert starts == []
    assert os.environ["ALE_BENCH_DATA"] == "/previous/dataset"


def test_missing_official_dependency_fails_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    monkeypatch.setitem(sys.modules, "ale_bench", None)
    verifier = create_verifier(
        {
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="optional official 'ale_bench' package"):
        verifier.verify(_request(task))
