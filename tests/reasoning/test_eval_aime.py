"""AIME eval seam: loader, deterministic checker, and the benchmark harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.eval import (
    DATASETS,
    FalsePositiveCertificationError,
    check_aime_answer,
    load_aime2024,
    load_aime2026,
    load_dataset,
    normalize_integer_answer,
    run_aime2024,
)
from alphaapollo.schema import (
    CandidateSubmission,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
)


def test_dataset_loads_thirty_problems_with_gold() -> None:
    problems = load_aime2024()
    assert len(problems) == 30
    assert all(p.problem and p.gold_answer for p in problems)
    assert all(normalize_integer_answer(p.gold_answer) is not None for p in problems)


def test_aime2026_loads_thirty_problems_with_scoreable_gold() -> None:
    problems = load_aime2026()
    assert len(problems) == 30
    assert all(p.problem and p.gold_answer for p in problems)
    assert all(p.year == "2026" for p in problems)
    # Every gold is a valid AIME integer in [0, 999].
    golds = [normalize_integer_answer(p.gold_answer) for p in problems]
    assert all(g is not None and 0 <= g <= 999 for g in golds)
    # Distinct problem ids.
    assert len({p.id for p in problems}) == 30


def test_load_dataset_dispatches_by_name_and_rejects_unknown() -> None:
    assert set(DATASETS) == {"aime2024_30", "aime2026_30"}
    assert len(load_dataset("aime2024_30")) == 30
    assert len(load_dataset("aime2026_30")) == 30
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("aime2099_30")


def test_checker_is_integer_normalized() -> None:
    assert check_aime_answer("204", "204") is True
    assert check_aime_answer("$204$", "204") is True
    assert check_aime_answer("204.", "204") is True
    assert check_aime_answer("205", "204") is False
    assert check_aime_answer(None, "204") is None
    assert check_aime_answer("no number here", "204") is None


@dataclass
class GoldParrotBackend:
    """A backend that boxes the gold answer -- to exercise the correct path."""

    answers: dict[str, str]
    calls: list[GenerationRequest] = field(default_factory=list)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        # Pick the gold whose problem text appears in the prompt.
        prompt = "\n".join(m["content"] for m in request.messages)
        boxed = "\\boxed{0}"
        for needle, ans in self.answers.items():
            if needle in prompt:
                boxed = f"\\boxed{{{ans}}}"
                break
        return GenerationResponse(
            candidates=(GenerationCandidate(content=f"Reasoning... {boxed}"),),
            usage={"total_tokens": 5},
        )


def _weak_verifier_factory(session_id, store):
    class WeakLLMVerifier:
        def verify(self, submission: CandidateSubmission) -> VerificationReport:
            return VerificationReport(verdict=Verdict.PASS, trust_level=1, is_solve=False)

    return WeakLLMVerifier()


def test_harness_runs_and_scores_but_weak_verifier_never_certifies(tmp_path: Path) -> None:
    problems = load_aime2024()[:3]
    backend = GoldParrotBackend({p.problem: p.gold_answer for p in problems})

    report = run_aime2024(
        backend,
        model="fake",
        verifier_factory=_weak_verifier_factory,
        workdir=tmp_path,
        problems=problems,
        max_rounds=1,
    )

    assert report.n == 3
    assert report.n_correct == 3  # scored vs gold outside the loop
    assert report.n_certified == 0  # a weak LLM verifier cannot certify
    assert report.false_positive_certifications == 0


def test_harness_certified_solves_are_correct_no_false_positive(tmp_path: Path) -> None:
    """The FP=0 invariant at benchmark scale: certified => correct."""
    problems = load_aime2024()[:2]
    backend = GoldParrotBackend({p.problem: p.gold_answer for p in problems})

    def certifying_factory(session_id, store):
        # A verifier that recomputes and certifies with a real, resolvable witness.
        artifacts = ArtifactStore(Path(str(store.trajectory_ref().location)).parent)

        class RecomputeVerifier:
            def verify(self, submission: CandidateSubmission) -> VerificationReport:
                witness = store.put_blob(
                    b"recompute-ok",
                    type_="deterministic-witness",
                    created_by="test.checker",
                )
                result = VerifierResult(
                    verifier_id="test.det",
                    layer=VerifierLayer.EXECUTABLE,
                    trust_level=2,
                    verdict=Verdict.PASS,
                    score=1.0,
                    witness=witness,
                    false_positive_risk=0.0,
                )
                return VerificationReport(
                    verdict=Verdict.PASS, trust_level=2, is_solve=True, results=[result]
                )

        _ = artifacts
        return RecomputeVerifier()

    report = run_aime2024(
        backend,
        model="fake",
        verifier_factory=certifying_factory,
        workdir=tmp_path,
        problems=problems,
        max_rounds=1,
    )

    assert report.n_certified == 2
    assert report.n_certified_correct == 2
    assert report.false_positive_certifications == 0


# --- Codex 2nd-pass regressions: checker grammar + harness fail-closed ---


def test_checker_rejects_disclaimers_and_prose() -> None:
    assert check_aime_answer("204 is not justified", "204") is None
    assert check_aime_answer("I cannot solve this; maybe 204?", "204") is None
    assert check_aime_answer("between 1 and 2", "1") is None


def test_checker_accepts_integral_decimal_and_prefixes() -> None:
    assert check_aime_answer("204.0", "204") is True
    assert check_aime_answer("answer: 204", "204") is True
    assert check_aime_answer("= 204", "204") is True


def test_harness_fails_closed_on_certified_wrong(tmp_path: Path) -> None:
    # Backend boxes 999 for every problem, but the verifier certifies anyway.
    class WrongBackend:
        def generate(self, request: GenerationRequest) -> GenerationResponse:
            return GenerationResponse(
                candidates=(GenerationCandidate(content="\\boxed{999}"),),
                usage={},
            )

    def certifying_factory(session_id, store):
        class BadCertifier:
            def verify(self, submission: CandidateSubmission) -> VerificationReport:
                witness = store.put_blob(b"x", type_="w", created_by="t")
                result = VerifierResult(
                    verifier_id="t",
                    layer=VerifierLayer.EXECUTABLE,
                    trust_level=2,
                    verdict=Verdict.PASS,
                    score=1.0,
                    witness=witness,
                    false_positive_risk=0.0,
                )
                return VerificationReport(
                    verdict=Verdict.PASS, trust_level=2, is_solve=True, results=[result]
                )

        return BadCertifier()

    with pytest.raises(FalsePositiveCertificationError):
        run_aime2024(
            WrongBackend(),
            model="m",
            verifier_factory=certifying_factory,
            workdir=tmp_path,
            problems=load_aime2024()[:1],
            max_rounds=1,
        )


def test_harness_rejects_negative_limit(tmp_path: Path) -> None:
    def f(s, store):
        class V:
            def verify(self, sub):
                return VerificationReport(verdict=Verdict.PASS, trust_level=1, is_solve=False)

        return V()

    with pytest.raises(ValueError, match="non-negative"):
        run_aime2024(
            GoldParrotBackend({}),
            model="m",
            verifier_factory=f,
            workdir=tmp_path,
            limit=-1,
        )


def test_reusing_workdir_does_not_merge_runs(tmp_path: Path) -> None:
    """MEDIUM (r3): two harness calls on the same workdir get disjoint trajectories."""
    problems = load_aime2024()[:1]
    backend = GoldParrotBackend({p.problem: p.gold_answer for p in problems})

    r1 = run_aime2024(
        backend,
        model="m",
        verifier_factory=_weak_verifier_factory,
        workdir=tmp_path,
        problems=problems,
        max_rounds=1,
    )
    r2 = run_aime2024(
        backend,
        model="m",
        verifier_factory=_weak_verifier_factory,
        workdir=tmp_path,
        problems=problems,
        max_rounds=1,
    )

    assert r1.n == 1 and r2.n == 1
    # Each invocation lands in its own run-NNNN directory, so no trajectory is shared.
    run_dirs = sorted(p.name for p in tmp_path.glob("run-*") if p.is_dir())
    assert run_dirs == ["run-0000", "run-0001"]
    events_0 = (tmp_path / "run-0000" / "p0000.jsonl").read_text().count("\n")
    events_1 = (tmp_path / "run-0001" / "p0000.jsonl").read_text().count("\n")
    # Each log holds exactly one run's events, not the merged six.
    assert events_0 == events_1 and events_0 > 0


def test_sparse_run_directory_namespace_does_not_collide(tmp_path: Path) -> None:
    """MEDIUM (r4): a pre-existing sparse/unrelated run-* dir must not break allocation."""
    (tmp_path / "run-0001").mkdir()  # sparse: 0000 missing
    (tmp_path / "run-notes").mkdir()  # unrelated non-numeric name
    problems = load_aime2024()[:1]
    backend = GoldParrotBackend({p.problem: p.gold_answer for p in problems})

    report = run_aime2024(
        backend,
        model="m",
        verifier_factory=_weak_verifier_factory,
        workdir=tmp_path,
        problems=problems,
        max_rounds=1,
    )

    assert report.n == 1  # did not raise FileExistsError
    assert (tmp_path / "run-0000").is_dir()  # allocated the genuinely unused suffix
