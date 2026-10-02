"""Protected ranking evaluation: image build, sandbox, submission, and budgets."""

from __future__ import annotations

import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alphaapollo.common.grader.bio import (
    EvaluationBudgetExhausted,
    EvaluationKey,
    EvaluationSandboxError,
    EvaluationSandboxUnavailable,
    FinalEvaluationBundle,
    PodmanEvaluationSandbox,
    PodmanRankingValidator,
    RankingSubmission,
    TestAlreadyConsumed,
    TestOnceLedger,
    ValidationBudget,
    evaluate_validation,
    load_packaged_bio_grading_config,
    run_aggregate,
)
from alphaapollo.common.grader.bio.ranking_evaluator import build_ranking_evaluator

INDEX = (EvaluationKey("a", "p"), EvaluationKey("b", "p"))


def submission():
    return RankingSubmission.validate(
        [
            {"pert": "a", "pheno": "p", "hit_score": 1},
            {"pert": "b", "pheno": "p", "hit_score": 0},
        ],
        INDEX,
    )


class FakeRunner:
    def __init__(self, *, fail=False, extra=False):
        self.calls = []
        self.fail = fail
        self.extra = extra

    def __call__(self, request):
        self.calls.append(request)
        if self.fail:
            raise RuntimeError("secret /label/path and candidate label")
        aggregates = {
            name: {"recall_at_budget": 0.5, "recall_at_fdr": 0.75}
            for name in request["submissions"]
        }
        if self.extra:
            aggregates[next(iter(aggregates))]["labels"] = [1, 0]
        return {"schema_version": 1, "aggregates": aggregates}


def test_strict_aggregate_schema_rejects_label_shaped_output():
    with pytest.raises(EvaluationSandboxError, match="non-aggregate"):
        run_aggregate(FakeRunner(extra=True), {"x": submission()})


def test_podman_command_has_no_network_mounts_or_writable_root():
    sandbox = PodmanEvaluationSandbox("registry.example/eval@sha256:" + "a" * 64)
    command = sandbox.command()
    assert "--interactive" in command
    assert "--pull=never" in command
    assert "--network=none" in command
    assert "--read-only" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "--cpus=1.0" in command
    assert not any(item in command for item in ("-v", "--volume", "--mount"))


def test_podman_command_can_use_explicit_cpu_affinity_fallback():
    sandbox = PodmanEvaluationSandbox(
        "registry.example/eval@sha256:" + "a" * 64,
        cpus=None,
        cpu_affinity="0",
    )
    command = sandbox.command()
    assert command[:4] == ("taskset", "--cpu-list", "0", "podman")
    assert not any(item.startswith("--cpus=") for item in command)


def test_podman_cleanup_failure_is_redacted_and_fails_closed():
    sandbox = PodmanEvaluationSandbox("registry.example/eval@sha256:" + "a" * 64)

    with (
        patch("subprocess.Popen", side_effect=OSError("runtime unavailable")),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess([], returncode=1),
        ),
        pytest.raises(EvaluationSandboxError, match="cleanup failed"),
    ):
        sandbox({"schema_version": 1})


def test_podman_runtime_exit_125_is_unavailable():
    sandbox = PodmanEvaluationSandbox("registry.example/eval@sha256:" + "a" * 64)
    process = type(
        "FailedPodman",
        (),
        {
            "stdin": object(),
            "stdout": object(),
            "returncode": 125,
            "poll": lambda self: 125,
        },
    )()

    with (
        patch("subprocess.Popen", return_value=process),
        patch(
            "alphaapollo.common.grader.bio.sandbox._bounded_exchange",
            return_value=b"",
        ),
        patch("alphaapollo.common.grader.bio.sandbox._force_remove_container"),
        pytest.raises(EvaluationSandboxUnavailable, match="runtime is unavailable"),
    ):
        sandbox({"schema_version": 1})


def test_validation_claim_happens_before_runner_failure():
    runner = FakeRunner(fail=True)
    budget = ValidationBudget(1)
    with pytest.raises(EvaluationSandboxError) as caught:
        evaluate_validation(runner, budget, submission())
    assert "secret" not in str(caught.value)
    assert budget.remaining == 0
    with pytest.raises(EvaluationBudgetExhausted):
        evaluate_validation(runner, budget, submission())


def test_test_once_claim_is_atomic_across_threads(tmp_path):
    ledger = TestOnceLedger(tmp_path)

    def claim():
        try:
            ledger.claim("frozen-task-v1")
            return "won"
        except TestAlreadyConsumed:
            return "lost"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: claim(), range(16)))
    assert results.count("won") == 1
    assert results.count("lost") == 15
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o700


def test_final_bundle_runs_all_rankings_once_and_then_is_consumed(tmp_path):
    runner = FakeRunner()
    bundle = FinalEvaluationBundle(
        runner=runner,
        ledger=TestOnceLedger(tmp_path),
        scope="task-digest+evaluator-digest",
        evaluation_index=INDEX,
    )
    result = bundle.evaluate(
        initial=submission(), final=submission(), controls={"mean": submission()}
    )
    assert len(runner.calls) == 1
    assert set(runner.calls[0]["submissions"]) == {"initial", "final", "control_mean"}
    assert result.controls["mean"].recall_at_fdr == 0.75
    with pytest.raises(TestAlreadyConsumed):
        bundle.evaluate(initial=submission(), final=submission(), controls={})


def test_invalid_final_preflight_does_not_consume_test(tmp_path):
    bundle = FinalEvaluationBundle(FakeRunner(), TestOnceLedger(tmp_path), "scope", INDEX)
    with pytest.raises(ValueError, match="missing"):
        bundle.evaluate(initial=submission(), final=[], controls={})
    assert not bundle.ledger.consumed("scope")


def test_evaluator_image_build_disables_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> SimpleNamespace:
        calls.append(argv)
        stdout = f"sha256:{'c' * 64}\n" if argv[1:3] == ["image", "inspect"] else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("alphaapollo.common.grader.bio.ranking_evaluator.subprocess.run", run)

    build_ranking_evaluator(
        labels={"G1": True, "G2": False},
        phenotype="target",
        split_column="split",
        grading=load_packaged_bio_grading_config(),
    )

    assert calls[0][0:4] == ["podman", "build", "--network=none", "--pull=false"]


def test_production_validator_decodes_full_rows_and_uses_podman(monkeypatch):
    seen = []

    def fake_run(self, request):
        seen.append(request)
        return {
            "schema_version": 1,
            "aggregates": {"validation": {"recall_at_budget": 0.25, "recall_at_fdr": 0.5}},
        }

    monkeypatch.setattr(PodmanEvaluationSandbox, "__call__", fake_run)
    sandbox = PodmanEvaluationSandbox("registry.example/eval@sha256:" + "a" * 64)
    index = (EvaluationKey("G1", "P1"), EvaluationKey("G1", "P2"))
    validator = PodmanRankingValidator(
        sandbox=sandbox,
        budget=ValidationBudget(1),
        evaluation_index=index,
        token_to_key={"g1:p1": index[0], "g1:p2": index[1]},
    )

    result = validator(ranking=("g1:p2", "g1:p1"))

    assert result["sandboxed"] is True
    assert result["recall_at_budget"] == 0.25
    rows = seen[0]["submissions"]["validation"]
    assert rows == [
        {"pert": "G1", "pheno": "P1", "hit_score": 1.0},
        {"pert": "G1", "pheno": "P2", "hit_score": 2.0},
    ]
    assert validator.budget.remaining == 0
