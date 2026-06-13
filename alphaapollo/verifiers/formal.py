"""The trust-3 formal layer: ``FormalVerifier`` (Lean compile-check) + SMT stub.

``FormalVerifier`` is the highest-trust verifier (VERIFY-02 / D-03/D-04). It is
*deterministic* — "the theorem compiles, with no ``sorry`` and no ``error:``" — so
it can never pass a wrong proof, which is exactly what makes miniF2F-Lean FP=0
achievable (threat T-02-17). Because the check is deterministic, a clean formal
pass is allowed to certify at ``trust_level == 3`` with ``false_positive_risk == 0.0``.

Lean is reached through an injectable :class:`~alphaapollo.verifiers.base.LeanRunner`
(the house GPU/Docker-free seam — RESEARCH.md Pattern 1):

  - **Production** = a Docker-backed runner driving the pinned
    ``alphaapollo-lean:v4.24.0`` image via ``SandboxManager.acquire("lean")`` →
    ``DockerBackend.exec("lake env lean <file>")`` (``DockerLeanRunner`` below).
  - **Tests** inject the CPU ``FakeLeanRunner`` from ``tests/verifiers/conftest.py``
    so the whole formal suite runs with no Docker daemon / no Lean image.

Decision logic (RESEARCH.md Pattern 3):

  - ``exit_code == 0`` AND no ``"sorry"`` AND no ``"error:"``  → ``PASS`` trust 3.
  - ``exit_code != 0`` OR ``"error:"`` present                → ``FAIL`` (known-bad /
    broken syntax — NO crash; threat T-02-18).
  - a ``"sorry"`` warning present                             → ``FAIL`` (incomplete).

The runner call is wrapped so broken/garbage input yields a ``FAIL``
``VerifierResult`` and NEVER an exception (VERIFY-02 "no crash" / threat T-02-18).

The SMT entry point (``verify_smt``) is defined in the interface but is a thin
deferred stub returning ``INCONCLUSIVE`` — there is no SMT gold set this phase
(D-04). Building z3/SMT is post-Phase-2.

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; no field added to the frozen ``VerifierResult``.
"""

from __future__ import annotations

import logging
from typing import Any

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.base import LeanRunner

logger = logging.getLogger(__name__)

# The Lean compile-check is deterministic -> the only layer allowed to certify at
# trust 3 (the highest). A clean formal pass cannot be a false positive (D-08).
_FORMAL_TRUST_LEVEL = 3

# Per-layer FP-risk floors (D-08): a clean formal pass is the gold standard -> 0.0.
# A formal fail is certain (the proof genuinely did not compile) -> also 0.0 risk.
_FP_RISK_ON_PASS = 0.0
_FP_RISK_ON_FAIL = 0.0

_VERIFIER_ID = "formal"
_SMT_VERIFIER_ID = "formal_smt"

# Markers in the Lean compiler output that disqualify a pass. ``sorry`` means the
# proof is incomplete (a placeholder); ``error:`` means a genuine compile error
# (a wrong proof or broken syntax). Both are matched case-insensitively.
_SORRY_MARKER = "sorry"
_ERROR_MARKER = "error:"


def _proof_text(candidate: Any) -> str:
    """Coerce a candidate into the Lean proof source string.

    Accepts a bare string (the proof source), or a mapping / object exposing a
    ``proof`` (or ``code``) attribute. Anything else is stringified — the
    downstream compile-check will simply fail on garbage, never crash.
    """
    if isinstance(candidate, str):
        return candidate
    if isinstance(candidate, dict):
        for key in ("proof", "code", "source"):
            if key in candidate:
                return str(candidate[key])
        return str(candidate)
    for attr in ("proof", "code", "source"):
        value = getattr(candidate, attr, None)
        if value is not None:
            return str(value)
    return str(candidate)


def _is_clean_compile(exit_code: int, stdout: str, stderr: str) -> bool:
    """True iff the Lean output is a clean compile: exit 0, no ``sorry``, no ``error:``.

    Both streams are inspected (Lean writes diagnostics to stderr, but some
    drivers fold them into stdout) and the markers are matched case-insensitively
    so ``"declaration uses 'sorry'"`` and ``"error:"`` are both caught.
    """
    if exit_code != 0:
        return False
    combined = f"{stdout or ''}\n{stderr or ''}".lower()
    if _SORRY_MARKER in combined:
        return False
    if _ERROR_MARKER in combined:
        return False
    return True


class FormalVerifier:
    """Trust-3 Lean compile-check verifier over an injectable ``LeanRunner`` (VERIFY-02).

    ``verify(candidate, spec)`` compiles the candidate Lean proof and maps a clean
    compile ("compiles, no ``sorry``, no ``error:``") to ``PASS`` trust 3 and
    everything else to ``FAIL`` — and NEVER raises: a broken/garbage proof that
    makes the runner blow up is caught and returned as a ``FAIL`` ``VerifierResult``
    (VERIFY-02 "no crash" / threat T-02-18).

    The optional ``store`` / ``witness_writer`` collaborator (wired in 02-05 Task 2)
    persists the proof source + compile log as a retrievable witness on a pass; when
    absent, a pass still emits a correct ``VerifierResult`` (witness is ``None``).
    """

    def __init__(self, runner: LeanRunner, *, witness_writer: Any | None = None) -> None:
        self._runner = runner
        self._witness_writer = witness_writer

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Compile ``candidate`` and judge it at trust 3 (VERIFY-02). Never raises.

        Args:
            candidate: The Lean proof source (a string, or a mapping/object with a
                ``proof``/``code`` field). Broken syntax / garbage is judged
                ``FAIL`` without crashing — the runner call is wrapped.
            spec: The frozen ``ProblemSpec``. ``domain == FORMAL`` +
                ``success_criteria`` ``"lean4 theorem {name} compiles with no sorry"``
                is the routing key (see :func:`is_formal_problem`); routing itself
                is the VerifierGraph's job (02-06).

        Returns:
            A frozen ``VerifierResult`` at ``layer=FORMAL`` / ``trust_level=3`` —
            ``PASS`` (``false_positive_risk=0.0``) on a clean compile, ``FAIL``
            otherwise. On a pass with a wired witness writer, ``witness`` carries an
            ``ArtifactRef`` to the stored proof + compile log.
        """
        # Domain-gating: the formal Docker/Lean layer judges ONLY formal problems;
        # for a non-FORMAL spec (e.g. a CODE problem in the fixed graph ordering) it
        # votes INCONCLUSIVE without a spurious compile or a wasted container.
        # ``spec is None`` means "unrouted" (direct-runner use) → judge normally.
        if spec is not None and spec.domain is not Domain.FORMAL:
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.FORMAL,
                trust_level=_FORMAL_TRUST_LEVEL,
                verdict=Verdict.INCONCLUSIVE,
                score=0.0,
                false_positive_risk=_FP_RISK_ON_FAIL,
                details={"inapplicable": "non-formal domain"},
            )
        proof = _proof_text(candidate)

        try:
            exit_code, stdout, stderr = self._runner(proof)
        except Exception as exc:  # noqa: BLE001 — never-raise boundary (VERIFY-02/T-02-18)
            # A broken/garbage proof (or a runner error) must NOT crash the graph —
            # it is a deterministic FAIL, not an exception.
            logger.warning("FormalVerifier runner failed; returning FAIL: %s", exc)
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.FORMAL,
                trust_level=_FORMAL_TRUST_LEVEL,
                verdict=Verdict.FAIL,
                score=0.0,
                false_positive_risk=_FP_RISK_ON_FAIL,
                details={"error": type(exc).__name__, "reason": "runner_failed"},
            )

        if _is_clean_compile(exit_code, stdout, stderr):
            witness = self._maybe_write_witness(proof, exit_code, stdout, stderr, spec)
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.FORMAL,
                trust_level=_FORMAL_TRUST_LEVEL,
                verdict=Verdict.PASS,
                score=1.0,
                witness=witness,
                false_positive_risk=_FP_RISK_ON_PASS,
                details={"exit_code": exit_code},
            )

        # Not a clean compile: a non-zero exit / error / sorry -> FAIL. Record a
        # stable reason so the verdict is replayable (XCUT-04 / threat T-02-19).
        reason = _fail_reason(exit_code, stdout, stderr)
        return VerifierResult(
            verifier_id=_VERIFIER_ID,
            layer=VerifierLayer.FORMAL,
            trust_level=_FORMAL_TRUST_LEVEL,
            verdict=Verdict.FAIL,
            score=0.0,
            false_positive_risk=_FP_RISK_ON_FAIL,
            details={"exit_code": exit_code, "reason": reason},
        )

    def verify_smt(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:  # noqa: ARG002
        """SMT entry point — a thin deferred stub (D-04).

        There is no SMT gold set in Phase 2, so the SMT path cannot be exercised
        for FP=0; it is intentionally a no-trust ``INCONCLUSIVE`` stub. The real
        z3/SMT body is post-Phase-2. The signature mirrors :meth:`verify` so the
        graph can call it uniformly once a body lands.
        """
        return VerifierResult(
            verifier_id=_SMT_VERIFIER_ID,
            layer=VerifierLayer.FORMAL,
            trust_level=0,  # no trust contribution — stub only (D-04)
            verdict=Verdict.INCONCLUSIVE,
            score=0.0,
            false_positive_risk=0.0,
            details={"stub": "smt_deferred_post_phase_2"},
        )

    def _maybe_write_witness(
        self,
        proof: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        spec: ProblemSpec,
    ) -> Any | None:
        """Persist the proof source + compile log as a witness, if a writer is wired.

        Returns the ``ArtifactRef`` on success, ``None`` when no writer is injected
        (a pass still emits a correct ``VerifierResult`` — witness is optional). A
        witness-write failure must NOT turn a genuine pass into a crash: it is logged
        and swallowed (the verdict stands; threat T-02-18 — never raise).
        """
        if self._witness_writer is None:
            return None
        try:
            return self._witness_writer.write_formal_witness(
                proof=proof,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                problem_statement=spec.problem_statement,
            )
        except Exception as exc:  # noqa: BLE001 — a witness failure must not crash a pass
            logger.warning("FormalVerifier witness write failed (verdict unaffected): %s", exc)
            return None


def _fail_reason(exit_code: int, stdout: str, stderr: str) -> str:
    """Classify a non-clean compile into a stable reason string (replayable)."""
    combined = f"{stdout or ''}\n{stderr or ''}".lower()
    if _ERROR_MARKER in combined:
        return "compile_error"
    if _SORRY_MARKER in combined:
        return "incomplete_sorry"
    if exit_code != 0:
        return "nonzero_exit"
    return "unknown"


# ===========================================================================
# Production LeanRunner (Docker-backed; NOT exercised in the GPU/Docker-free suite)
# ===========================================================================
class DockerLeanRunner:
    """Production ``LeanRunner``: drives the pinned Lean image via the Docker backend.

    Writes the candidate proof into the pinned miniF2F project tree inside the
    ``alphaapollo-lean:v4.24.0`` container and runs ``lake env lean <file>`` through
    ``SandboxManager.acquire("lean")`` → ``DockerBackend.exec(...)`` (RESEARCH.md
    Pattern 3). The container runs offline (``--network=none``; threat T-02-21).
    This path requires a Docker daemon + the built image and is therefore exercised
    only by the ``lean``-marked tests, NOT the quick suite.

    The Lean image build is paused at 02-01's blocking-human checkpoint; this runner
    is the prod wiring it slots into once the image lands (02-07).
    """

    def __init__(
        self,
        sandbox_manager: Any,
        *,
        proof_path: str = "/work/proof.lean",
        workdir: str = "/work",
    ) -> None:
        self._sandbox_manager = sandbox_manager
        self._proof_path = proof_path
        self._workdir = workdir

    def __call__(self, proof: str) -> tuple[int, str, str]:
        """Compile ``proof`` in the Lean container and return ``(exit, stdout, stderr)``."""
        backend = self._sandbox_manager.acquire("lean")
        try:
            # Write the candidate proof into the pinned project tree, then compile.
            heredoc = f"cat > {self._proof_path} <<'APOLLO_EOF'\n{proof}\nAPOLLO_EOF"
            backend.exec(heredoc)
            # MUST run from the pinned project root (/work): `lake env` resolves the
            # mathlib LEAN_PATH from the project's lakefile + .lake build cache. The
            # Docker WORKDIR is /work, but CLISandboxEnv tracks its own cwd from "/",
            # so without an explicit `cd /work` lake cannot find Mathlib ("unknown
            # module prefix 'Mathlib'"). Surfaced by the 02-07 real-data exit gate
            # (02-05 only exercised this path via FakeLeanRunner).
            record = backend.exec(f"cd {self._workdir} && lake env lean {self._proof_path}")
            return record.exit_code, record.stdout, record.stderr
        finally:
            backend.release()


# ===========================================================================
# Routing (Pattern 4 / D-13)
# ===========================================================================
def is_formal_problem(spec: ProblemSpec) -> bool:
    """True when ``spec`` routes to ``FormalVerifier`` (FORMAL + lean4-compile criterion).

    Mirrors :func:`alphaapollo.verifiers.executable.is_aime_answer_problem`: a
    ``ProblemSpec`` with ``domain == FORMAL`` and a
    ``"lean4 theorem {name} compiles with no sorry"`` success-criterion is judged by
    the trust-3 formal layer (``schema/ingest.py`` writes this routing key).
    """
    from alphaapollo.schema.enums import Domain  # local import: avoid top-level cycle noise

    if spec.domain is not Domain.FORMAL:
        return False
    return any("lean4" in c.lower() and "compile" in c.lower() for c in spec.success_criteria)


__all__ = [
    "FormalVerifier",
    "DockerLeanRunner",
    "is_formal_problem",
]
