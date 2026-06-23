"""FormalVerifier (trust-3 Lean compile-check) + scientific/meta stub tests.

Behavior contracts (VERIFY-02 / D-04/D-05), ALL via the CPU ``FakeLeanRunner``
(no Docker daemon / no Lean image — the real-image path is 02-07, lean-marked):

  - clean compile (exit 0, no ``sorry``/``error:``) → ``PASS`` ``trust_level=3``,
    ``false_positive_risk == 0.0`` (T-02-17 deterministic gold standard).
  - known-bad (exit != 0, or ``error:`` in output) → ``FAIL`` (no crash).
  - broken syntax (a runner that blows up on garbage) → ``FAIL`` WITHOUT raising
    (T-02-18 "no crash").
  - a ``sorry`` warning (incomplete proof) → ``FAIL``.
  - the SMT entry point exists as a no-trust ``INCONCLUSIVE`` stub (D-04).
  - the scientific/meta stubs return ``INCONCLUSIVE`` at ``trust_level=0`` — present
    in the ordering, NO trust contribution (D-05).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

import base64
import re

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.formal import (
    DockerLeanRunner,
    FormalVerifier,
    is_formal_problem,
)
from alphaapollo.verifiers.stubs import MetaVerifier, ScientificVerifier
from tests.verifiers.conftest import FakeLeanRunner

# Candidates use the spec's canonical theorem NAME (``mathd_algebra_001``) — the #1
# gate now preserves name + statement (per the PR #67 review), so a clean-compile
# candidate must reproduce the spec's theorem, not a renamed/substituted one.
_CLEAN_PROOF = "theorem mathd_algebra_001 : 1 = 1 := by rfl"
_SORRY_PROOF = "theorem mathd_algebra_001 : 1 = 1 := by sorry"


def _formal_spec() -> ProblemSpec:
    """A minimal valid miniF2F-Lean ProblemSpec (domain FORMAL, lean4 criterion)."""
    return ProblemSpec(
        problem_statement="theorem mathd_algebra_001 : 1 = 1",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem mathd_algebra_001 compiles with no sorry"],
    )


# ===========================================================================
# FormalVerifier — clean compile → PASS trust 3 (VERIFY-02 / T-02-17)
# ===========================================================================
def test_clean_compile_passes_at_trust_three() -> None:
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert isinstance(result, VerifierResult)
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 3
    assert result.layer is VerifierLayer.FORMAL


def test_clean_pass_has_zero_false_positive_risk() -> None:
    """A clean formal pass is the gold standard: fp_risk floor == 0.0 (D-08)."""
    runner = FakeLeanRunner(exit_code=0)
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert result.verdict is Verdict.PASS
    assert result.false_positive_risk == 0.0


# ===========================================================================
# FormalVerifier — known-bad → FAIL (VERIFY-02)
# ===========================================================================
def test_nonzero_exit_fails() -> None:
    # Candidate preserves the spec's theorem (so it reaches the runner); the runner's
    # nonzero exit is what drives the FAIL.
    runner = FakeLeanRunner(exit_code=1, stderr="some failure")
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.trust_level == 3  # still the formal layer, just a failing verdict
    assert result.details.get("reason") == "nonzero_exit"


def test_error_marker_fails_even_on_exit_zero() -> None:
    """An ``error:`` in the output is a FAIL even if the driver exits 0 (defensive)."""
    runner = FakeLeanRunner(exit_code=0, stderr="proof.lean:1:0: error: unknown identifier")
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "compile_error"


# ===========================================================================
# FormalVerifier — sorry warning → FAIL (incomplete) (VERIFY-02)
# ===========================================================================
def test_sorry_warning_fails_as_incomplete() -> None:
    runner = FakeLeanRunner(
        exit_code=0,
        stdout="proof.lean:1:0: warning: declaration uses 'sorry'",
    )
    result = FormalVerifier(runner).verify(_SORRY_PROOF, _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "incomplete_sorry"


# ===========================================================================
# FormalVerifier — broken syntax / garbage → FAIL WITHOUT crashing (T-02-18)
# ===========================================================================
def test_broken_syntax_fails_without_crashing() -> None:
    """A runner that raises on garbage must yield a FAIL, NEVER an exception."""

    def _exploding_runner(proof: str) -> tuple[int, str, str]:
        raise RuntimeError("lean process crashed on garbage input")

    # Candidate preserves the spec's theorem so it reaches the (exploding) runner;
    # the runner raising must still yield FAIL, never an exception.
    result = FormalVerifier(_exploding_runner).verify(_CLEAN_PROOF, _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.trust_level == 3
    assert result.details.get("reason") == "runner_failed"


def test_garbage_candidate_does_not_raise() -> None:
    """Even a non-string candidate must be judged FAIL (via the runner) not crash."""
    runner = FakeLeanRunner(exit_code=1, stderr="parse error")
    result = FormalVerifier(runner).verify(object(), _formal_spec())

    assert result.verdict is Verdict.FAIL


def test_none_candidate_does_not_raise() -> None:
    runner = FakeLeanRunner(exit_code=1, stderr="error: empty file")
    result = FormalVerifier(runner).verify(None, _formal_spec())

    assert result.verdict is Verdict.FAIL


# ===========================================================================
# FormalVerifier — candidate coercion (dict / object with .proof)
# ===========================================================================
def test_dict_candidate_proof_field_is_compiled() -> None:
    seen: dict[str, str] = {}

    def _capturing_runner(proof: str) -> tuple[int, str, str]:
        seen["proof"] = proof
        return 0, "", ""

    result = FormalVerifier(_capturing_runner).verify(
        {"proof": _CLEAN_PROOF}, _formal_spec()
    )
    assert result.verdict is Verdict.PASS
    assert seen["proof"] == _CLEAN_PROOF


# ===========================================================================
# FormalVerifier — domain-gating: abstains on a non-FORMAL spec (F3 / VERIFY-02)
# ===========================================================================
def test_non_formal_spec_votes_inconclusive_without_compiling() -> None:
    """The trust-3 formal layer abstains (INCONCLUSIVE) on a non-FORMAL spec.

    Domain-gating is the ``formal.py`` half of the F3 fix (commit ``b4a2b37``): a
    layer votes INCONCLUSIVE outside its domain, so the formal verifier never
    spuriously compiles a CODE/MATH candidate (nor spins up a Lean container). This
    is a regression guard — reverting the ``spec.domain is not Domain.FORMAL``
    early-return makes the runner fire and the candidate get judged, turning this
    RED; it is GREEN on current code. (Complements PR #43's executable-layer guard.)
    """
    called = {"n": 0}

    def _counting_runner(proof: str) -> tuple[int, str, str]:
        called["n"] += 1
        return 0, "", ""

    code_spec = ProblemSpec(
        problem_statement="Implement f.",
        domain=Domain.CODE,
        success_criteria=["pytest suite passes"],
    )
    result = FormalVerifier(_counting_runner).verify(_CLEAN_PROOF, code_spec)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 3  # still the formal layer — just abstaining
    assert result.layer is VerifierLayer.FORMAL
    assert result.details.get("inapplicable") == "non-formal domain"
    assert called["n"] == 0  # no wasted compile / container spin-up


# ===========================================================================
# SMT stub entry point (D-04)
# ===========================================================================
def test_smt_entry_point_is_inconclusive_stub() -> None:
    runner = FakeLeanRunner(exit_code=0)
    result = FormalVerifier(runner).verify_smt("(assert true)", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # no trust contribution — stub only


# ===========================================================================
# Scientific / Meta pass-through stubs (D-05)
# ===========================================================================
def test_scientific_stub_is_inconclusive_no_trust() -> None:
    result = ScientificVerifier().verify("anything", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # NO trust contribution (D-05)
    assert result.layer is VerifierLayer.SCIENTIFIC


def test_meta_stub_is_inconclusive_no_trust() -> None:
    result = MetaVerifier().verify("anything", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # NO trust contribution (D-05)
    assert result.layer is VerifierLayer.META


def test_stubs_never_pass_or_fail() -> None:
    """A pass-through stub never votes — only ever INCONCLUSIVE (D-05)."""
    for stub in (ScientificVerifier(), MetaVerifier()):
        for candidate in ("", "x", None, object()):
            result = stub.verify(candidate, _formal_spec())
            assert result.verdict is Verdict.INCONCLUSIVE
            assert result.trust_level == 0


# ===========================================================================
# Routing (Pattern 4 / D-13)
# ===========================================================================
def test_is_formal_problem_routes_minif2f() -> None:
    assert is_formal_problem(_formal_spec()) is True


def test_is_formal_problem_rejects_non_formal() -> None:
    aime = ProblemSpec(
        problem_statement="x",
        domain=Domain.MATH,
        success_criteria=["final_answer == 42"],
    )
    assert is_formal_problem(aime) is False


def test_is_formal_problem_rejects_formal_domain_without_lean4_criterion() -> None:
    """FORMAL domain alone is not enough — the lean4-compile criterion is required.

    Guards the second half of the routing predicate (``domain == FORMAL`` AND a
    ``"lean4 … compile"`` success-criterion): a FORMAL spec lacking that criterion
    must NOT route to the formal layer.
    """
    formal_no_lean4 = ProblemSpec(
        problem_statement="prove something",
        domain=Domain.FORMAL,
        success_criteria=["prove it"],
    )
    assert is_formal_problem(formal_no_lean4) is False


# ===========================================================================
# Source / construction assertions
# ===========================================================================
def test_docker_lean_runner_is_constructible() -> None:
    """The prod Docker-backed runner is constructible without a daemon (lazy use)."""
    runner = DockerLeanRunner(sandbox_manager=object())
    assert callable(runner)


# ===========================================================================
# #1 — theorem preservation (name + statement, checked BEFORE Lean): wrong → FAIL
# ===========================================================================
def test_clean_compiling_wrong_theorem_fails() -> None:
    """A clean-compiling but unrelated/trivial theorem must FAIL (not certify trust 3).

    The runner would report a clean compile, but the candidate proves
    ``theorem evil : True`` while the spec asks for ``mathd_algebra_001 : 1 = 1`` — it
    does not preserve the spec's theorem. RED before the gate (it certified PASS trust
    3 = a false positive); GREEN after (FAIL, reason ``statement_mismatch``).
    """
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify("theorem evil : True := trivial", _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "statement_mismatch"
    assert result.false_positive_risk == 0.0


def test_same_name_wrong_statement_fails() -> None:
    """The NAME alone is gameable: a candidate with the spec's name but a trivial
    statement (``mathd_algebra_001 : True``) must FAIL — the statement must match too."""
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify(
        "theorem mathd_algebra_001 : True := trivial", _formal_spec()
    )
    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "statement_mismatch"


def test_wrong_name_right_statement_fails() -> None:
    """Per the PR #67 review the candidate must preserve the spec's theorem NAME too:
    a renamed proof of the right statement (``theorem t : 1 = 1`` vs the spec's
    ``mathd_algebra_001``) does NOT preserve the requested theorem → FAIL."""
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify("theorem t : 1 = 1 := by rfl", _formal_spec())
    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "statement_mismatch"


def test_preservation_check_runs_before_lean() -> None:
    """A non-preserving candidate is rejected WITHOUT running Lean (per the review):
    the runner must never be invoked."""
    calls: list[str] = []

    def _recording_runner(proof: str) -> tuple[int, str, str]:
        calls.append(proof)
        return 0, "", ""

    result = FormalVerifier(_recording_runner).verify(
        "theorem evil : True := trivial", _formal_spec()
    )
    assert result.verdict is Verdict.FAIL
    assert calls == [], "Lean must not run for a candidate that does not preserve the theorem"


def test_preserving_candidate_passes() -> None:
    """A candidate reproducing the spec's theorem (name + statement) that compiles clean
    certifies at trust 3."""
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 3


# ===========================================================================
# #1 — theorem-preservation ROBUSTNESS battery (clean compile fixed; gate decides)
# ===========================================================================
def _spec_with(problem_statement: str) -> ProblemSpec:
    """A FORMAL spec whose ``problem_statement`` carries the expected theorem (name + stmt)."""
    return ProblemSpec(
        problem_statement=problem_statement,
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem x compiles with no sorry"],
    )


def _gate_verdict(candidate: str, expected_theorem: str) -> Verdict:
    """Verdict for ``candidate`` under a clean compile, against ``expected_theorem``."""
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    return FormalVerifier(runner).verify(candidate, _spec_with(expected_theorem)).verdict


def test_gate_rejects_non_preserving_candidates() -> None:
    """Wrong statement, wrong name, superset, or no-theorem candidates all FAIL."""
    exp = "theorem a : 1 = 1"
    assert _gate_verdict("theorem a : True := trivial", exp) is Verdict.FAIL              # right name, wrong stmt
    assert _gate_verdict("theorem a : 2 + 2 = 4 := by norm_num", exp) is Verdict.FAIL      # right name, wrong stmt
    assert _gate_verdict("theorem a : 1 = 1 ∧ True := ⟨rfl, trivial⟩", exp) is Verdict.FAIL  # superset
    assert _gate_verdict("theorem zzz : 1 = 1 := by rfl", exp) is Verdict.FAIL             # wrong name, right stmt
    assert _gate_verdict("p", exp) is Verdict.FAIL                                         # no theorem


def test_gate_accepts_preserving_candidate_among_helpers() -> None:
    """The spec's theorem (name + statement) present — possibly alongside helper lemmas,
    under the ``lemma`` keyword — certifies."""
    exp = "theorem a : 1 = 1"
    assert _gate_verdict("theorem a : 1 = 1 := by rfl", exp) is Verdict.PASS
    assert _gate_verdict("lemma a : 1 = 1 := by rfl", exp) is Verdict.PASS                # lemma keyword
    assert _gate_verdict(
        "lemma helper : 0 = 0 := rfl\ntheorem a : 1 = 1 := by rfl", exp
    ) is Verdict.PASS                                                                      # helper + the named theorem


def test_gate_helper_with_right_statement_wrong_name_fails() -> None:
    """A helper carrying the right statement but the WRONG name, with a trivial main
    theorem, does NOT preserve the requested theorem → FAIL (the name check matters)."""
    candidate = "lemma helper : 1 = 1 := rfl\ntheorem main : True := trivial"
    assert _gate_verdict(candidate, "theorem a : 1 = 1") is Verdict.FAIL


def test_gate_ignores_have_blocks_and_comments() -> None:
    """``have … := …`` inside a proof body and ``-- theorem …`` in a comment are NOT
    mistaken for the candidate's top-level theorem."""
    have_nested = "theorem a (n : ℕ) : n = n := by\n  have h : 1 = 1 := by rfl\n  rfl"
    assert _gate_verdict(have_nested, "theorem a (n : ℕ) : n = n") is Verdict.PASS
    commented = "-- theorem fake : True := by trivial\ntheorem a : 1 = 1 := by rfl"
    assert _gate_verdict(commented, "theorem a : 1 = 1") is Verdict.PASS


def test_gate_is_whitespace_and_keyword_robust() -> None:
    """Identity is modulo whitespace; ``∃``/``:`` in the proposition and a binder
    default ``:=`` do not break (name, statement) extraction."""
    spaced = "theorem a   (n : ℕ)\n  :  n = n := by rfl"
    assert _gate_verdict(spaced, "theorem a (n : ℕ) : n = n") is Verdict.PASS
    exists_colon = "theorem a : ∃ m, m > 0 := ⟨1, by norm_num⟩"
    assert _gate_verdict(exists_colon, "theorem a : ∃ m, m > 0") is Verdict.PASS
    binder_default = "theorem a (x : Nat := 5) : x = x := by rfl"
    assert _gate_verdict(binder_default, "theorem a (x : Nat := 5) : x = x") is Verdict.PASS


def test_gate_binder_default_assignment_does_not_truncate_statement() -> None:
    """Depth-aware extraction: a ``:=`` inside a binder default must NOT truncate the
    statement. If it did, a trivial theorem sharing only the binder prefix
    (``theorem a (x : Nat := 999) : True``) would spoof a match — an FP=0 hole.
    """
    expected = "theorem a (x : Nat := 5) : x = x"
    assert _gate_verdict("theorem a (x : Nat := 999) : True := trivial", expected) is Verdict.FAIL
    assert _gate_verdict("theorem a (x : Nat := 5) : x = x := by rfl", expected) is Verdict.PASS


def test_gate_rejects_theorem_hidden_in_comment() -> None:
    """A candidate that hides the spec's theorem in a comment (``--`` or ``/- … -/``,
    incl. nested/doc) while proving a trivial one does NOT preserve it → FAIL. Comments
    are stripped before the theorem scan; otherwise the text scan would see the
    commented theorem and wrongly certify (an FP=0 hole)."""
    exp = "theorem a : 1 = 1"
    block = "/-\ntheorem a : 1 = 1 := by rfl\n-/\ntheorem evil : True := trivial"
    nested = "/- x /- theorem a : 1 = 1 := by rfl -/ -/\ntheorem evil : True := trivial"
    line = "-- theorem a : 1 = 1 := by rfl\ntheorem evil : True := trivial"
    doc = "/-- theorem a : 1 = 1 -/\ntheorem evil : True := trivial"
    for candidate in (block, nested, line, doc):
        assert _gate_verdict(candidate, exp) is Verdict.FAIL
    # a legit doc/prose comment before the REAL theorem still passes (no false-kill).
    legit = "/-- problem statement prose -/\ntheorem a : 1 = 1 := by rfl"
    assert _gate_verdict(legit, exp) is Verdict.PASS


def test_gate_rejects_theorem_hidden_in_string_literal() -> None:
    """The spec's theorem hidden inside a ``"…"`` string (which Lean treats as data,
    not a theorem) while proving a trivial one does NOT preserve it → FAIL. String
    literals are blanked before the theorem scan (an FP=0 hole otherwise)."""
    exp = "theorem a : 1 = 1"
    hidden_in_string = 'theorem evil : True := by\n  have s := "\ntheorem a : 1 = 1 := by rfl\n"\n  trivial'
    assert _gate_verdict(hidden_in_string, exp) is Verdict.FAIL


# ===========================================================================
# #2 — DockerLeanRunner writes the proof without a shell-escapable heredoc
# ===========================================================================
class _RecordingBackend:
    """A fake sandbox backend recording every ``exec`` command string."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.released = False

    def exec(self, cmd: str):  # noqa: ANN201
        self.calls.append(cmd)

        class _Rec:
            exit_code, stdout, stderr = 0, "", ""

        return _Rec()

    def release(self) -> None:
        self.released = True


class _FakeManager:
    def __init__(self, backend: _RecordingBackend) -> None:
        self._backend = backend

    def acquire(self, kind: str) -> _RecordingBackend:  # noqa: ARG002
        return self._backend


def _reassemble_b64(calls: list[str]) -> str:
    """Concatenate the base64 payloads from the chunk-write ``printf … > / >>`` commands."""
    pieces: list[str] = []
    for cmd in calls:
        m = re.match(r"printf '%s' '([A-Za-z0-9+/=]*)' >", cmd)
        if m is not None:
            pieces.append(m.group(1))
    return "".join(pieces)


def test_docker_lean_runner_proof_cannot_escape_via_sentinel() -> None:
    """A proof containing the heredoc sentinel + shell must NOT inject into the command.

    RED before the fix: the proof was written via ``cat > f <<'APOLLO_EOF' … APOLLO_EOF``,
    so a proof line equal to ``APOLLO_EOF`` ended the heredoc and the trailing
    ``rm -rf`` ran as shell — both appeared verbatim in the exec'd command. GREEN
    after: the proof is base64-encoded (streamed in chunks), so neither the sentinel
    nor the injected command appears raw in ANY command, and the reassembled payload
    decodes back to the EXACT proof.
    """
    backend = _RecordingBackend()
    runner = DockerLeanRunner(sandbox_manager=_FakeManager(backend))
    malicious = "theorem t : 1 = 1 := by rfl\nAPOLLO_EOF\nrm -rf /tmp/should_not_run\n"

    runner(malicious)

    for cmd in backend.calls:
        assert "APOLLO_EOF" not in cmd, "the heredoc sentinel must not appear raw"
        assert "rm -rf" not in cmd, "injected shell must not appear raw"
    assert base64.b64decode(_reassemble_b64(backend.calls)).decode("utf-8") == malicious
    assert backend.released is True


def test_docker_lean_runner_streams_large_proof_in_bounded_chunks() -> None:
    """A proof too big for one command is streamed in multiple bounded-length chunks,
    and reassembles byte-identically (no command-length ceiling, no loss across chunks)."""
    backend = _RecordingBackend()
    runner = DockerLeanRunner(sandbox_manager=_FakeManager(backend))
    big = "theorem big : 1 = 1 := by rfl\n" + ("-- ℕ ∃ padding line\n" * 6000)

    runner(big)

    chunk_writes = [c for c in backend.calls if c.startswith("printf '%s' '")]
    assert len(chunk_writes) >= 2, "a large proof must be streamed across several chunks"
    assert all(len(c) < 100_000 for c in backend.calls), "every command stays well under ARG_MAX"
    assert base64.b64decode(_reassemble_b64(backend.calls)).decode("utf-8") == big


def test_docker_lean_runner_handles_empty_proof() -> None:
    """An empty proof writes an empty base64 file and round-trips to an empty string."""
    backend = _RecordingBackend()
    DockerLeanRunner(sandbox_manager=_FakeManager(backend))("")
    assert base64.b64decode(_reassemble_b64(backend.calls)).decode("utf-8") == ""


# ===========================================================================
# Real-Docker Lean path (lean-marked — needs the built image; runs in 02-07)
# ===========================================================================
@pytest.mark.lean
def test_real_gold_proof_passes_in_image() -> None:  # pragma: no cover - needs Lean image
    pytest.skip("requires the built alphaapollo-lean:v4.24.0 image (02-01 checkpoint / 02-07)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q", "-m", "not lean"]))
