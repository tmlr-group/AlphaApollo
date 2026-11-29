"""Contract tests for the task-owned ALE-Bench adapter."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib import resources
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
from alphadiana.data_preprocess.math.ale_bench import (
    ALE_BENCH_CODE_LANGUAGE,
    ALE_BENCH_SOURCE_REVISION,
    AleBenchDataError,
    load_catalog,
    load_tasks,
    task_from_problem,
    workflow_input,
)
from alphadiana.data_preprocess.math.task import MathTask, metadata_record

from alphaapollo.domains.math.verification.ale_bench import AleBenchVerifier, create_verifier
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import load_workflow_config, read_config_mapping

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "ale_bench"
PACKAGE_ROOT = Path(__file__).resolve().parents[5] / "examples" / "math" / "ale_bench"
WORKFLOW_PATH = resources.files("alphaapollo.configs").joinpath(
    "domains/math/ale_bench/one_shot.yaml"
)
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

    def case_gen(self, seeds: list[int]) -> list[str]:
        self.calls.append(("case_gen", json.dumps(seeds), {}))
        return [f"generated-case-{seed}" for seed in seeds]

    def case_eval(
        self,
        inputs: list[str],
        code: str,
        code_language: str,
        **options: Any,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "case_eval",
                code,
                {"inputs": inputs, "code_language": code_language, **options},
            )
        )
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
) -> MathTask:
    return task_from_problem(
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
    task: MathTask,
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
        metadata=(
            {**dict(task.metadata), "workflow_input_id": task.input_id}
            if metadata is None
            else metadata
        ),
    )


def _write_task_archive(
    root: Path,
    *,
    task_id: str = "ahc017",
    score_direction: str = "minimize",
    statement: str | None = None,
    example_input: str = "official sample input\n",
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
        "image_files": {"./images/diagram.png": ["diagram.png"]},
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
        archive.writestr(f"{task_id}//example_input.txt", example_input)
        archive.writestr(f"{task_id}//example_output.txt", "official sample output\n")
        archive.writestr(f"{task_id}//tools/README.md", "official tools guide\n")
        archive.writestr(f"{task_id}//images/diagram.png", b"fixture-png")


def _write_dataset(root: Path, *tasks: tuple[str, str]) -> None:
    selected = tasks or (("ahc017", "minimize"),)
    catalog = "".join(f"{task_id}\n" for task_id, _ in selected)
    (root / "problem_ids.txt").write_text(catalog, encoding="utf-8")
    (root / "problem_ids_lite.txt").write_text(catalog, encoding="utf-8")
    for task_id, score_direction in selected:
        _write_task_archive(root, task_id=task_id, score_direction=score_direction)


def _verifier(
    sessions: dict[str, FakeAleSession],
    tasks: tuple[MathTask, ...],
    **options: Any,
) -> AleBenchVerifier:
    return AleBenchVerifier(
        task_inputs=tasks,
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: (sessions[task_id], "1.6.1"),
        **options,
    )


def test_verifier_accepts_historical_workflow_inputs() -> None:
    task = _task_input()
    workflow_task = WorkflowInput(
        input_id=task.input_id,
        problem=task.problem,
        metadata=task.metadata,
    )
    session = FakeAleSession(_fixture("accepted_public.json"))
    verifier = _verifier({task.input_id: session}, (workflow_task,))

    result = verifier.verify(_request(task))

    assert result.verdict == "pass"
    assert len(session.calls) == 1


def test_workflow_input_alias_returns_independent_task_data() -> None:
    assert workflow_input is task_from_problem
    assert isinstance(_task_input(), MathTask)


@pytest.fixture
def audited_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "upstream"
    package = root / "src" / "ale_bench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# official fixture\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='ale_bench'\n", encoding="utf-8")
    monkeypatch.setattr(
        "alphaapollo.domains.math.verification.ale_bench.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    return root


def _official_module(
    upstream_root: Path,
    *,
    version: str,
    start: object,
    data: object,
) -> SimpleNamespace:
    return SimpleNamespace(
        __file__=str(upstream_root / "src" / "ale_bench" / "__init__.py"),
        __version__=version,
        start=start,
        data=data,
    )


def test_load_tasks_preserves_official_statement_verbatim(
    tmp_path: Path,
) -> None:
    (tmp_path / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    statement = f"{STATEMENTS['ahc017']}\n"
    _write_task_archive(tmp_path, statement=statement)

    tasks = load_tasks(tmp_path)

    assert len(tasks) == 1
    task = tasks[0]
    assert isinstance(task, MathTask)
    assert task.input_id == "ahc017"
    assert task.problem == statement
    assert task.metadata["benchmark"] == "ale_bench"
    assert task.metadata["task_id"] == "ahc017"
    assert task.metadata["score_direction"] == "minimize"
    assert task.metadata["code_language"] == ALE_BENCH_CODE_LANGUAGE
    assert task.metadata["source_revision"] == ALE_BENCH_SOURCE_REVISION
    asset_directory = Path(task.metadata["public_asset_directory"])
    assert asset_directory.is_absolute()
    assert not asset_directory.exists()
    assert task.metadata["statement_sha256"] == hashlib.sha256(statement.encode()).hexdigest()
    assets = task.metadata["public_assets"]
    assert assets["example_input"] == "official sample input\n"
    assert assets["example_output"] == "official sample output\n"
    assert assets["tools_readme"] == "official tools guide\n"
    assert assets["statement_images"][0]["reference"] == "./images/diagram.png"
    frame = assets["statement_images"][0]["frames"][0]
    assert frame["source_archive_member"] == "ahc017//images/diagram.png"
    assert frame["path"] == "images/diagram.png"
    assert frame["sha256"] == hashlib.sha256(b"fixture-png").hexdigest()
    assert frame["size_bytes"] == len(b"fixture-png")
    assert "data_base64" not in frame
    canonical_assets = json.dumps(
        assets,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    assert task.metadata["public_assets_sha256"] == hashlib.sha256(canonical_assets).hexdigest()
    assert len(task.metadata["catalog_sha256"]) == 64
    assert len(task.metadata["archive_sha256"]) == 64
    public_projection = f"{task.problem}\n{metadata_record(task.metadata)!r}"
    assert "99991" not in public_projection
    assert "must-not-enter-workflow-input" not in public_projection
    assert str((tmp_path / "ahc017.zip").resolve()) not in public_projection


def test_public_image_isolated_and_reachable_from_an_agent_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_dataset(dataset)
    task = load_tasks(dataset)[0]
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(dataset),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )
    workspace = tmp_path / "agent-workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    asset_directory = Path(task.metadata["public_asset_directory"])
    frame = task.metadata["public_assets"]["statement_images"][0]["frames"][0]
    content = (asset_directory / frame["path"]).read_bytes()

    assert hashlib.sha256(content).hexdigest() == frame["sha256"]
    assert [
        path.relative_to(asset_directory).as_posix()
        for path in asset_directory.rglob("*")
        if path.is_file()
    ] == ["images/diagram.png"]
    verifier.close()
    assert not asset_directory.exists()


def test_verifier_cleanup_is_scoped_to_its_public_asset_directories(tmp_path: Path) -> None:
    first_dataset = tmp_path / "first"
    second_dataset = tmp_path / "second"
    first_dataset.mkdir()
    second_dataset.mkdir()
    _write_dataset(first_dataset)
    _write_dataset(second_dataset)
    _write_task_archive(second_dataset, example_input="different public sample\n")
    first_task = load_catalog(first_dataset, _materialize_public_assets=True)[0]
    first_verifier = AleBenchVerifier(
        task_inputs=(first_task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda _task_id: None,
    )
    second_task = load_catalog(second_dataset, _materialize_public_assets=True)[0]
    second_directory = Path(second_task.metadata["public_asset_directory"])

    first_verifier.close()

    assert second_directory.is_dir()
    second_verifier = AleBenchVerifier(
        task_inputs=(second_task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda _task_id: None,
    )
    second_verifier.close()
    assert not second_directory.exists()


def test_recipe_keeps_official_inputs_under_ignored_package_paths() -> None:
    run_config = read_config_mapping(PACKAGE_ROOT / "config.yaml")
    verifier_config = run_config["verifiers"]["benchmark"]["options"]["config"]
    assert verifier_config["data_dir"] == "data"
    assert verifier_config["upstream_root"] == "upstream"
    assert verifier_config["evaluation_split"] == "public"
    ignored_paths = set((PACKAGE_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    assert {"/data", "/upstream"} <= ignored_paths

    setup = (PACKAGE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "examples/math/ale_bench/upstream" in setup
    assert "--local-dir examples/math/ale_bench/data" in setup
    assert "ln -s" not in setup

    assert not (PACKAGE_ROOT / "instances").exists()
    assert not (PACKAGE_ROOT / "official").exists()


def test_submission_rules_remain_in_workflow() -> None:
    run_config = read_config_mapping(PACKAGE_ROOT / "config.yaml")

    runtime_options = run_config["runtimes"]["solver"]["options"]
    assert {"keep_workspaces", "reuse_workspace", "workspace_root"}.isdisjoint(runtime_options)

    workflow = load_workflow_config(WORKFLOW_PATH)
    solver_role = next(role for role in workflow.roles if role.id == "algorithm_engineer")
    assert "self-contained C++20 program" in (solver_role.system_prompt or "")
    assert solver_role.input_template is not None
    assert "{problem}" in solver_role.input_template
    assert "{metadata}" in solver_role.input_template
    assert "public_asset_directory" in solver_role.input_template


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
    assert result.details["outcome_kind"] == "valid_score"
    assert result.details["source_revision"] == ALE_BENCH_SOURCE_REVISION
    assert result.details["dataset_provenance"] == {
        "catalog_sha256": "a" * 64,
        "archive_sha256": "b" * 64,
        "public_assets_sha256": task.metadata["public_assets_sha256"],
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


def test_private_verifier_rejects_a_second_attempt_before_starting_a_session() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    sessions: list[FakeAleSession] = []

    def start(_task_id: str) -> tuple[FakeAleSession, str]:
        session = FakeAleSession(
            _fixture("accepted_private.json"),
            task_id="ahc039",
            score_direction="maximize",
        )
        sessions.append(session)
        return session, "1.6.1"

    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=start,
        evaluation_split="private",
    )

    verifier.verify(_request(task, request_id="final-one"))
    with pytest.raises(RuntimeError, match="final-only.*already evaluated"):
        verifier.verify(_request(task, request_id="final-two"))

    assert len(sessions) == 1


def test_private_verifier_rejects_duplicate_task_in_batch_before_any_session() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    starts: list[str] = []
    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: starts.append(task_id),
        evaluation_split="private",
    )

    with pytest.raises(RuntimeError, match="final-only.*duplicate tasks"):
        verifier.verify_batch(
            (
                _request(task, request_id="duplicate-one"),
                _request(task, request_id="duplicate-two"),
            )
        )

    assert starts == []


def test_failed_private_attempt_remains_consumed() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    starts: list[str] = []

    def fail_start(task_id: str) -> tuple[object, str]:
        starts.append(task_id)
        raise RuntimeError("judge unavailable")

    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=fail_start,
        evaluation_split="private",
    )

    with pytest.raises(RuntimeError, match="judge unavailable"):
        verifier.verify(_request(task, request_id="failed-final"))
    with pytest.raises(RuntimeError, match="final-only.*already evaluated"):
        verifier.verify(_request(task, request_id="retry-final"))

    assert starts == ["ahc039"]


def test_private_verifier_allows_one_final_attempt_for_each_distinct_task() -> None:
    tasks = (
        _task_input("ahc017", score_direction="minimize"),
        _task_input("ahc039", score_direction="maximize"),
    )
    sessions: list[FakeAleSession] = []

    def start(task_id: str) -> tuple[FakeAleSession, str]:
        result = (
            _fixture("accepted_public.json")
            if task_id == "ahc017"
            else _fixture("accepted_private.json")
        )
        session = FakeAleSession(
            result,
            task_id=task_id,
            score_direction="minimize" if task_id == "ahc017" else "maximize",
        )
        sessions.append(session)
        return session, "1.6.1"

    verifier = AleBenchVerifier(
        task_inputs=tasks,
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=start,
        evaluation_split="private",
    )

    results = verifier.verify_batch(
        tuple(_request(task, request_id=f"final-{task.input_id}") for task in tasks)
    )

    assert [result.verdict for result in results] == ["pass", "pass"]
    assert len(sessions) == 2


def test_private_claim_is_atomic_across_concurrent_requests() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    entered = Event()
    release = Event()
    sessions: list[FakeAleSession] = []

    def start(_task_id: str) -> tuple[FakeAleSession, str]:
        session = FakeAleSession(
            _fixture("accepted_private.json"),
            task_id="ahc039",
            score_direction="maximize",
        )
        sessions.append(session)
        entered.set()
        if not release.wait(timeout=5.0):
            raise RuntimeError("concurrency fixture timed out")
        return session, "1.6.1"

    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=start,
        evaluation_split="private",
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(verifier.verify, _request(task, request_id="concurrent-one"))
        assert entered.wait(timeout=5.0)
        second = pool.submit(verifier.verify, _request(task, request_id="concurrent-two"))
        with pytest.raises(RuntimeError, match="final-only.*already evaluated"):
            second.result(timeout=5.0)
        release.set()
        assert first.result(timeout=5.0).verdict == "pass"

    assert len(sessions) == 1


def test_public_verifier_remains_repeatable() -> None:
    task = _task_input()
    sessions: list[FakeAleSession] = []

    def start(_task_id: str) -> tuple[FakeAleSession, str]:
        session = FakeAleSession(_fixture("accepted_public.json"))
        sessions.append(session)
        return session, "1.6.1"

    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=start,
    )

    first = verifier.verify(_request(task, request_id="public-one"))
    second = verifier.verify(_request(task, request_id="public-two"))

    assert [first.verdict, second.verdict] == ["pass", "pass"]
    assert len(sessions) == 2
    assert all(session.closed for session in sessions)


def test_injected_ale_session_is_diagnostic_without_provenance_guards() -> None:
    task = _task_input()
    result = _verifier(
        {"ahc017": FakeAleSession(_fixture("accepted_public.json"))},
        (task,),
    ).verify(_request(task))

    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0


def test_ale_request_rejects_mismatched_workflow_input_identity() -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))
    request = _request(
        task,
        metadata={**dict(task.metadata), "workflow_input_id": "ahc039"},
    )

    with pytest.raises(ValueError, match="task_id does not match workflow_input_id"):
        _verifier({"ahc017": session}, (task,)).verify(request)

    assert session.calls == []


def test_audited_trust_requires_source_and_archive_reattestation() -> None:
    task = _task_input()

    with pytest.raises(ValueError, match="requires source and archive re-attestation"):
        AleBenchVerifier(
            task_inputs=(task,),
            source_revision=ALE_BENCH_SOURCE_REVISION,
            session_factory=lambda task_id: (
                FakeAleSession(_fixture("accepted_public.json")),
                "1.6.1",
            ),
            trust_level=2,
            false_positive_risk=0.0,
        )


def test_public_verifier_can_use_a_bounded_case_subset() -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))
    verifier = _verifier(
        {"ahc017": session},
        (task,),
        n_public_cases=2,
    )

    result = verifier.verify(_request(task))

    assert result.verdict == "pass"
    assert result.details["evaluation_settings"]["n_public_cases"] == 2
    assert session.calls == [
        ("case_gen", "[0, 1]", {}),
        (
            "case_eval",
            "int main() { return 0; }",
            {
                "inputs": ["generated-case-0", "generated-case-1"],
                "code_language": "cpp20",
                "judge_version": "202301",
                "skip_local_visualization": True,
                "reuse_containers": False,
            },
        ),
    ]
    assert session.closed is True


def test_public_case_subset_validates_full_and_lite_limits() -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))

    with pytest.raises(ValueError, match="cannot exceed 50"):
        _verifier({"ahc017": session}, (task,), n_public_cases=51)
    with pytest.raises(ValueError, match="cannot exceed 5"):
        _verifier(
            {"ahc017": session},
            (task,),
            lite_version=True,
            n_public_cases=6,
        )


def test_rejected_submission_has_no_common_score() -> None:
    rejected = deepcopy(_fixture("accepted_public.json"))
    rejected["overall_judge_result"] = "WRONG_ANSWER"
    rejected["overall_absolute_score"] = 0
    rejected["case_results"][0]["judge_result"] = "WRONG_ANSWER"
    rejected["case_results"][0]["absolute_score"] = 0
    rejected["case_results"][0]["error_str"] = "output has the wrong number of lines"
    rejected["case_results"][0]["message"] = "format check failed"
    task = _task_input()
    session = FakeAleSession(rejected)
    verifier = _verifier({"ahc017": session}, (task,))

    result = verifier.verify(_request(task))

    assert result.verdict == "fail"
    assert result.details["valid"] is False
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] is None
    assert result.details["score"] is None
    assert result.details["outcome_kind"] == "invalid_output"
    assert result.details["metrics"]["absolute_score"] == 0
    assert result.details["metrics"]["cases"][0]["error"] == (
        "output has the wrong number of lines"
    )
    assert result.details["metrics"]["cases"][0]["message"] == "format check failed"
    assert "Accepted: 1/2 public cases" in result.feedback
    assert "Public case 0: WRONG_ANSWER; score=0;" in result.feedback
    assert "output has the wrong number of lines" in result.feedback
    assert "format check failed" in result.feedback
    assert "Public case 1: ACCEPTED; score=4251; execution_time_seconds=0.14." in result.feedback


@pytest.mark.parametrize(
    ("judge_result", "diagnostic"),
    [
        # Diagnostics captured from the ahc001 BF16 screening run.
        ("WRONG_ANSWER", "Wrong answer.\nrectangles 3 and 4 overlap"),
        (
            "COMPILATION_ERROR",
            "Failed to compile the code.\nStandard error:\n"
            "Main.cpp:165:50: error: cannot convert 'Company*' to 'int*' in initialization",
        ),
        ("RUNTIME_ERROR", "Segmentation fault"),
        ("TIME_LIMIT_EXCEEDED", "Time limit exceeded"),
    ],
)
def test_public_feedback_keeps_diagnostics_once_without_raw_judge_payload(
    judge_result: str, diagnostic: str
) -> None:
    judged = deepcopy(_fixture("accepted_public.json"))
    judged["overall_judge_result"] = judge_result
    judged["overall_absolute_score"] = 0
    for case in judged["case_results"]:
        case.update(
            judge_result=judge_result,
            absolute_score=0,
            message=diagnostic,
            error_str=diagnostic,
            input="DO_NOT_SERIALIZE_INPUT",
            output="DO_NOT_SERIALIZE_OUTPUT",
            expected_value="DO_NOT_SERIALIZE_REFERENCE",
        )
    task = _task_input()
    result = _verifier({"ahc017": FakeAleSession(judged)}, (task,)).verify(_request(task))

    assert result.feedback.count(diagnostic) == 1
    assert "Accepted: 0/2 public cases" in result.feedback
    assert f"Public case 0: {judge_result}" in result.feedback
    assert f"Public case 1: {judge_result}" in result.feedback
    assert "DO_NOT_SERIALIZE" not in result.feedback


def test_private_feedback_does_not_expose_case_diagnostics() -> None:
    judged = deepcopy(_fixture("accepted_private.json"))
    for case in judged["case_results"]:
        case["message"] = "PRIVATE_CASE_DIAGNOSTIC"
        case["error_str"] = "PRIVATE_CASE_ERROR"
    task = _task_input()
    result = _verifier(
        {"ahc017": FakeAleSession(judged)}, (task,), evaluation_split="private"
    ).verify(_request(task))

    assert "PRIVATE_CASE" not in result.feedback
    assert "Public case" not in result.feedback
    assert "execution_time_seconds" not in result.feedback
    assert result.details["metrics"]["cases"][0]["message"] == "PRIVATE_CASE_DIAGNOSTIC"


def test_public_feedback_bounds_and_marks_long_diagnostics() -> None:
    judged = deepcopy(_fixture("accepted_public.json"))
    judged["case_results"] = [
        {
            **judged["case_results"][0],
            "judge_result": "COMPILATION_ERROR",
            "message": f"Main.cpp:{index}: error: " + "x" * 5000,
        }
        for index in range(5)
    ]
    judged["overall_judge_result"] = "COMPILATION_ERROR"
    task = _task_input()
    result = _verifier({"ahc017": FakeAleSession(judged)}, (task,)).verify(_request(task))

    summary, diagnostics = result.feedback.split("\n", 1)
    assert "COMPILATION_ERROR" in summary
    assert len(diagnostics) <= 12000
    assert "[Diagnostic truncated]" in diagnostics
    assert diagnostics.endswith("[Public case feedback truncated]")
    assert "Main.cpp:0: error:" in diagnostics


@pytest.mark.parametrize(
    ("judge_result", "verdict", "outcome_kind"),
    [
        ("COMPILE_ERROR", "fail", "compilation_error"),
        ("RUNTIME_ERROR", "fail", "runtime_error"),
        ("TIME_LIMIT_EXCEEDED", "fail", "runtime_error"),
        ("INTERNAL_ERROR", "inconclusive", "infrastructure_failure"),
    ],
)
def test_official_failures_have_stable_diagnostic_categories(
    judge_result: str,
    verdict: str,
    outcome_kind: str,
) -> None:
    rejected = deepcopy(_fixture("accepted_public.json"))
    rejected["overall_judge_result"] = judge_result
    rejected["overall_absolute_score"] = 0
    rejected["case_results"][0]["judge_result"] = judge_result
    rejected["case_results"][0]["absolute_score"] = 0
    task = _task_input()
    verifier = _verifier({"ahc017": FakeAleSession(rejected)}, (task,))

    result = verifier.verify(_request(task))

    assert result.verdict == verdict
    assert result.details["valid"] is False
    assert result.details["score"] is None
    assert result.details["outcome_kind"] == outcome_kind


def test_case_level_runtime_failure_is_not_hidden_by_aggregate_wrong_answer() -> None:
    rejected = deepcopy(_fixture("accepted_public.json"))
    rejected["overall_judge_result"] = "WRONG_ANSWER"
    rejected["overall_absolute_score"] = 0
    rejected["case_results"][0]["judge_result"] = "TIME_LIMIT_EXCEEDED"
    rejected["case_results"][0]["absolute_score"] = 0
    task = _task_input()
    verifier = _verifier({"ahc017": FakeAleSession(rejected)}, (task,))

    result = verifier.verify(_request(task))

    assert result.verdict == "fail"
    assert result.details["outcome_kind"] == "runtime_error"


def test_preflight_binds_official_session_without_scoring() -> None:
    task = _task_input("ahc039", score_direction="maximize")
    session = FakeAleSession(
        _fixture("accepted_public.json"),
        task_id="ahc039",
        score_direction="maximize",
    )
    verifier = _verifier({"ahc039": session}, (task,))

    result = verifier.preflight("ahc039")

    assert result == {
        "benchmark": "ale_bench",
        "task_id": "ahc039",
        "problem_type": "batch",
        "score_direction": "maximize",
        "evaluation_split": "public",
        "source_revision": ALE_BENCH_SOURCE_REVISION,
        "toolkit_version": "1.6.1",
        "status": "ready",
    }
    assert session.calls == []
    assert session.closed is True


def test_preflight_rejects_unknown_task_without_starting_a_session() -> None:
    task = _task_input()
    starts: list[str] = []
    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: starts.append(task_id),
    )

    with pytest.raises(ValueError, match="unknown ALE-Bench task_id"):
        verifier.preflight("unknown")

    assert starts == []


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
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path, ("ahc017", "minimize"), ("ahc039", "maximize"))
    (tmp_path / "problem_ids_lite.txt").write_text("ahc017\n", encoding="utf-8")
    task = load_catalog(tmp_path, catalog_filename="problem_ids_lite.txt")[0]
    session = FakeAleSession(_fixture("accepted_public.json"))
    starts: list[tuple[dict[str, Any], str | None, Path]] = []
    tool_roots: list[Path] = []

    data_module = types.SimpleNamespace(tempfile=tempfile)

    def start(**options: Any) -> FakeAleSession:
        cache = Path(os.environ["ALE_BENCH_CACHE"])
        (cache / "created-by-session.txt").write_text("temporary", encoding="utf-8")
        tool_root = Path(data_module.tempfile.mkdtemp(prefix="official-ale-tools-"))
        (tool_root / "generated-tool.txt").write_text("temporary", encoding="utf-8")
        tool_roots.append(tool_root)
        starts.append((options, os.environ.get("ALE_BENCH_DATA"), cache))
        return session

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=start,
            data=data_module,
        ),
    )
    previous_tempdir = tmp_path / "previous-tempdir"
    previous_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(previous_tempdir))
    monkeypatch.setenv("ALE_BENCH_DATA", "/previous/dataset")
    monkeypatch.setenv("ALE_BENCH_CACHE", "/previous/cache")
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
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
            starts[0][2],
        )
    ]
    assert os.environ["ALE_BENCH_DATA"] == "/previous/dataset"
    assert os.environ["ALE_BENCH_CACHE"] == "/previous/cache"
    assert not starts[0][2].exists()
    assert tempfile.tempdir == str(previous_tempdir)
    assert data_module.tempfile is tempfile
    assert tool_roots and all(not path.exists() for path in tool_roots)
    assert session.closed is True
    assert result.details["toolkit_version"] == "1.6.1"
    assert result.trust_level == 2
    assert result.false_positive_risk == 0.0

    full_only_task = load_tasks(tmp_path)[1]
    with pytest.raises(ValueError, match="unknown ALE-Bench task_id 'ahc039'"):
        verifier.verify(_request(full_only_task))
    assert len(starts) == 1


def test_official_session_start_failure_removes_cache_and_restores_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    cache_paths: list[Path] = []
    data_module = types.SimpleNamespace(tempfile=tempfile)

    def start(**options: Any) -> FakeAleSession:
        cache = Path(os.environ["ALE_BENCH_CACHE"])
        (cache / "partial-start.txt").write_text("temporary", encoding="utf-8")
        cache_paths.append(cache)
        tool_root = Path(data_module.tempfile.mkdtemp(prefix="partial-official-tools-"))
        (tool_root / "generated-tool.txt").write_text("temporary", encoding="utf-8")
        cache_paths.append(tool_root)
        raise RuntimeError("session start failed")

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=start,
            data=data_module,
        ),
    )
    monkeypatch.setenv("ALE_BENCH_DATA", "/previous/dataset")
    monkeypatch.setenv("ALE_BENCH_CACHE", "/previous/cache")
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="session start failed"):
        verifier.verify(_request(task))

    assert cache_paths and all(not path.exists() for path in cache_paths)
    assert os.environ["ALE_BENCH_DATA"] == "/previous/dataset"
    assert os.environ["ALE_BENCH_CACHE"] == "/previous/cache"
    assert data_module.tempfile is tempfile


def test_official_evaluation_failure_removes_session_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    session = FakeAleSession(_fixture("accepted_public.json"))
    cache_paths: list[Path] = []
    data_module = types.SimpleNamespace(tempfile=tempfile)

    def start(**options: Any) -> FakeAleSession:
        cache = Path(os.environ["ALE_BENCH_CACHE"])
        (cache / "evaluation.txt").write_text("temporary", encoding="utf-8")
        cache_paths.append(cache)
        tool_root = Path(data_module.tempfile.mkdtemp(prefix="evaluation-official-tools-"))
        (tool_root / "generated-tool.txt").write_text("temporary", encoding="utf-8")
        cache_paths.append(tool_root)
        return session

    def fail_evaluation(code: str, **options: Any) -> dict[str, Any]:
        raise RuntimeError("official evaluator failed")

    monkeypatch.setattr(session, "public_eval", fail_evaluation)
    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=start,
            data=data_module,
        ),
    )
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="official evaluator failed"):
        verifier.verify(_request(task))

    assert session.closed is True
    assert cache_paths and all(not path.exists() for path in cache_paths)
    assert data_module.tempfile is tempfile


def test_official_verifier_rejects_archive_changed_before_session_start(
    tmp_path: Path,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )
    _write_task_archive(tmp_path, example_input="changed before evaluation\n")

    with pytest.raises(RuntimeError, match="changed after task loading"):
        verifier.verify(_request(task))


def test_official_verifier_rejects_archive_changed_during_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    session = FakeAleSession(_fixture("accepted_public.json"))
    data_module = types.SimpleNamespace(tempfile=tempfile)

    def mutate_archive(code: str, **options: Any) -> dict[str, Any]:
        _write_task_archive(tmp_path, example_input="changed during evaluation\n")
        return _fixture("accepted_public.json")

    monkeypatch.setattr(session, "public_eval", mutate_archive)
    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=lambda **options: session,
            data=data_module,
        ),
    )
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="changed after task loading"):
        verifier.verify(_request(task))

    assert session.closed is True


def test_factory_defaults_to_the_full_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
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
    data_module = types.SimpleNamespace(tempfile=tempfile)

    def start(**options: Any) -> FakeAleSession:
        task_id = options["problem_id"]
        starts.append((task_id, options["lite_version"]))
        return sessions[task_id]

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=start,
            data=data_module,
        ),
    )
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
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


def test_official_evaluator_failure_closes_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))

    def fail_evaluation(code: str, **options: Any) -> dict[str, Any]:
        raise RuntimeError("official evaluator failed")

    monkeypatch.setattr(session, "public_eval", fail_evaluation)
    verifier = _verifier({"ahc017": session}, (task,))

    with pytest.raises(RuntimeError, match="official evaluator failed"):
        verifier.verify(_request(task))

    assert session.closed is True


def test_unsupported_session_version_closes_session() -> None:
    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))
    verifier = AleBenchVerifier(
        task_inputs=(task,),
        source_revision=ALE_BENCH_SOURCE_REVISION,
        session_factory=lambda task_id: (session, "1.5.0"),
    )

    with pytest.raises(RuntimeError, match="Unsupported ALE-Bench toolkit version"):
        verifier.verify(_request(task))

    assert session.closed is True


def test_factory_rejects_unknown_config_and_unaudited_revision(
    tmp_path: Path,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    base = {
        "upstream_root": str(audited_upstream),
        "data_dir": str(tmp_path),
        "source_revision": ALE_BENCH_SOURCE_REVISION,
    }

    with pytest.raises(ValueError, match="missing keys.*upstream_root"):
        create_verifier({key: value for key, value in base.items() if key != "upstream_root"})
    with pytest.raises(ValueError, match="unknown keys"):
        create_verifier({**base, "task_id": "ahc017"})
    with pytest.raises(ValueError, match="audited ALE-Bench revision"):
        create_verifier({**base, "source_revision": "moving-main"})


def test_factory_requires_an_attestable_pinned_upstream_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_dataset(tmp_path)
    upstream = tmp_path / "unattested-upstream"
    (upstream / "src" / "ale_bench").mkdir(parents=True)
    (upstream / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "ale_bench", raising=False)
    monkeypatch.setattr(
        "alphaapollo.domains.math.verification.ale_bench.audit_git_checkout",
        lambda *args, **kwargs: False,
    )

    with pytest.raises(ValueError, match="must be a Git checkout at the audited revision"):
        create_verifier(
            {
                "upstream_root": str(upstream),
                "data_dir": str(tmp_path),
                "source_revision": ALE_BENCH_SOURCE_REVISION,
            }
        )


def test_official_source_is_audited_before_and_after_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    session = FakeAleSession(_fixture("accepted_public.json"))
    data_module = types.SimpleNamespace(tempfile=tempfile)
    audits: list[tuple[Path, str, tuple[str, ...]]] = []

    def audit(
        root: Path,
        *,
        expected_revision: str,
        relevant_paths: tuple[str, ...],
    ) -> bool:
        audits.append((root, expected_revision, relevant_paths))
        return True

    monkeypatch.setattr("alphaapollo.domains.math.verification.ale_bench.audit_git_checkout", audit)
    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.6.1",
            start=lambda **options: session,
            data=data_module,
        ),
    )
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    assert verifier.verify(_request(task)).verdict == "pass"

    assert len(audits) == 3
    assert all(root == audited_upstream.resolve() for root, _, _ in audits)
    assert all(revision == ALE_BENCH_SOURCE_REVISION for _, revision, _ in audits)
    assert all(paths == ("pyproject.toml", "src/ale_bench") for _, _, paths in audits)


def test_official_session_rejects_package_imported_outside_audited_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )
    outside = tmp_path / "site-packages" / "ale_bench"
    outside.mkdir(parents=True)
    outside_init = outside / "__init__.py"
    outside_init.write_text("# wrong package\n", encoding="utf-8")
    starts: list[dict[str, Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        SimpleNamespace(
            __file__=str(outside_init),
            __version__="1.6.1",
            start=lambda **options: starts.append(options),
            data=types.SimpleNamespace(tempfile=tempfile),
        ),
    )

    with pytest.raises(RuntimeError, match="not from the configured audited upstream_root"):
        verifier.verify(_request(task))

    assert starts == []


def test_official_session_rechecks_import_binding_after_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    outside = tmp_path / "replacement" / "ale_bench"
    outside.mkdir(parents=True)
    outside_init = outside / "__init__.py"
    outside_init.write_text("# replacement package\n", encoding="utf-8")
    session = FakeAleSession(_fixture("accepted_public.json"))
    data_module = types.SimpleNamespace(tempfile=tempfile)
    module = _official_module(
        audited_upstream,
        version="1.6.1",
        start=lambda **options: session,
        data=data_module,
    )

    def replace_import(code: str, **options: Any) -> dict[str, Any]:
        module.__file__ = str(outside_init)
        return _fixture("accepted_public.json")

    monkeypatch.setattr(session, "public_eval", replace_import)
    monkeypatch.setitem(sys.modules, "ale_bench", module)
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="not from the configured audited upstream_root"):
        verifier.verify(_request(task))

    assert session.closed is True


def test_unsupported_toolkit_version_fails_before_session_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    starts: list[dict[str, Any]] = []
    data_module = types.SimpleNamespace(tempfile=tempfile)

    def start(**options: Any) -> FakeAleSession:
        starts.append(options)
        return FakeAleSession(_fixture("accepted_public.json"))

    monkeypatch.setitem(
        sys.modules,
        "ale_bench",
        _official_module(
            audited_upstream,
            version="1.5.0",
            start=start,
            data=data_module,
        ),
    )
    monkeypatch.setenv("ALE_BENCH_DATA", "/previous/dataset")
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError) as error:
        verifier.verify(_request(task))

    message = str(error.value)
    assert "expected '1.6.1'" in message
    assert "actual '1.5.0'" in message
    assert f"@{ALE_BENCH_SOURCE_REVISION}" in message
    assert starts == []
    assert os.environ["ALE_BENCH_DATA"] == "/previous/dataset"


def test_missing_official_dependency_fails_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited_upstream: Path,
) -> None:
    _write_dataset(tmp_path)
    task = load_tasks(tmp_path)[0]
    monkeypatch.setitem(sys.modules, "ale_bench", None)
    verifier = create_verifier(
        {
            "upstream_root": str(audited_upstream),
            "data_dir": str(tmp_path),
            "source_revision": ALE_BENCH_SOURCE_REVISION,
        }
    )

    with pytest.raises(RuntimeError, match="optional official 'ale_bench' package"):
        verifier.verify(_request(task))


@pytest.fixture
def prepared_ale(tmp_path, monkeypatch):
    from alphadiana.data_preprocess.math import prepare

    from alphaapollo.domains.math.verification import ale_bench
    from alphaapollo.domains.math.verification.native import PreparedMathVerifier
    from alphaapollo.workflows.config import _jsonable

    task = _task_input()
    session = FakeAleSession(_fixture("accepted_public.json"))
    official = _verifier({"ahc017": session}, (task,))
    monkeypatch.setattr(prepare, "load_catalog", lambda *args: (task,))
    monkeypatch.setattr(ale_bench, "create_verifier", lambda options: official)
    data = tmp_path / "tasks.jsonl"
    data.write_text(
        json.dumps({"id": task.input_id, "problem": task.problem, **_jsonable(task.metadata)})
        + "\n"
    )
    adapter = PreparedMathVerifier(
        "ale_bench",
        {
            "prepared_inputs": str(data),
            "prepared_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "mode": "iterative",
            "revision_budget": 1,
        },
    )
    try:
        yield adapter, task, session
    finally:
        adapter.close()


@pytest.mark.parametrize("empty_first", [False, True])
def test_native_empty_fenced_revision_retains_official_incumbent(prepared_ale, empty_first):
    from dataclasses import replace

    adapter, task, session = prepared_ale
    valid = _request(task)
    empty = replace(
        valid, request_id="empty", candidate="```cpp\n\n```", candidate_ref="empty-agent"
    )
    ordered = (empty, valid) if empty_first else (valid, empty)
    results = {request.request_id: adapter.verify(request) for request in ordered}
    assert results["empty"].verdict == "inconclusive"
    assert results["empty"].details["raw_score"] is None
    assert len(session.calls) == 1
    with pytest.raises(ValueError, match="budget"):
        adapter.verify(empty)
    final = replace(
        valid, request_id="final", metadata={**valid.metadata, "workflow_step_id": "finish"}
    )
    assert (
        adapter.select_candidate_ref(replace(final, candidate_ref="empty-agent"))
        == valid.candidate_ref
    )
    assert adapter.verify(final).details == results[valid.request_id].details


def test_empty_fence_does_not_mask_provenance_errors(prepared_ale):
    adapter, task, session = prepared_ale
    request = _request(
        task, "```cpp\n\n```", metadata={**task.metadata, "archive_sha256": "c" * 64}
    )
    with pytest.raises(ValueError, match="mismatched archive_sha256"):
        adapter.verify(request)
    assert not session.calls


def test_file_snapshot_is_scored_verbatim_without_markdown_extraction() -> None:
    task = _task_input()
    source = "\n// ```cpp\n// do not extract this comment\n// ```\nint main() {}\n"
    session = FakeAleSession(_fixture("accepted_public.json"))
    verifier = _verifier({task.input_id: session}, (task,))
    request = _request(task, source)
    from dataclasses import replace

    request = replace(
        request,
        metadata={
            **dict(request.metadata),
            "candidate_artifact": {
                "path": "solution.cpp",
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
            },
        },
    )
    try:
        result = verifier.verify(request)
        assert result.verdict == "pass"
        assert session.calls[0][1] == source
        with pytest.raises(ValueError, match="digest mismatch"):
            verifier.verify(replace(request, candidate=source + "// changed"))
        assert len(session.calls) == 1
    finally:
        verifier.close()


def _compiler_supports_cpp20(compiler: str) -> bool:
    import subprocess

    try:
        probe = subprocess.run(
            [compiler, "-std=c++20", "-x", "c++", "-fsyntax-only", "-"],
            input="",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def test_file_submission_workflow_compiles_frozen_cpp(tmp_path: Path) -> None:
    """Constructed judge boundary, but real C++ compilation and execution."""
    import shutil
    import subprocess

    from alphaapollo.reasoning.agents.external import FakeExternalSession
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime
    from alphaapollo.workflows.executor import WorkflowExecutor
    from alphaapollo.workflows.plans import WorkflowPlan as Workflow

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is unavailable")
    if not _compiler_supports_cpp20(compiler):
        pytest.skip("g++ does not support -std=c++20")
    source = "#include <iostream>\nint main() { std::cout << 42; }\n"

    class WritingAgent(FakeExternalSession):
        def run(self, task, *, workspace):
            (workspace / "solution.cpp").write_text(source)
            return super().run(task, workspace=workspace)

    class CompilingJudge(FakeAleSession):
        def public_eval(self, code, **options):
            # The runtime already cleaned its temporary workspace. Compile only
            # the frozen submission passed through the real workflow/verifier.
            submitted = tmp_path / "submitted.cpp"
            submitted.write_bytes(code.encode())
            binary = tmp_path / "submitted"
            subprocess.run(
                [compiler, "-std=c++20", str(submitted), "-o", str(binary)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            result = subprocess.run(
                [str(binary)], check=True, capture_output=True, text=True, timeout=5
            )
            assert result.stdout == "42"
            return super().public_eval(code, **options)

    task = _task_input()
    session = CompilingJudge(_fixture("accepted_public.json"))
    verifier = _verifier({task.input_id: session}, (task,))
    runtime = ExternalAgentRuntime(
        lambda: WritingAgent(answer="Done; see solution.cpp."),
        agent="fake",
        model="test",
        workspace_root=tmp_path / "agent",
        candidate_file="solution.cpp",
    )
    try:
        workflow = Workflow.from_config(load_workflow_config(WORKFLOW_PATH))
        result = WorkflowExecutor(
            workflow, runtimes={"solver": runtime}, verifiers={"benchmark": verifier}
        ).run(
            WorkflowInput(
                input_id=task.input_id,
                problem=task.problem,
                metadata=task.metadata,
            )
        )
        assert result.output.verdict == "pass"
        assert session.calls[0][1] == source
    finally:
        runtime.close()
        verifier.close()
