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

import base64
import logging
import re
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

# #1 theorem-preservation (FP=0, threat T-02-17): a candidate certifies only if it
# preserves the SPEC's theorem — both the NAME and the STATEMENT (the proposition
# after the name, up to ``:=``) — not merely "some Lean compiles". Without this a
# trivial substitute (``theorem evil : True := trivial``) or a same-name-wrong-body
# (``theorem <real_name> : True := trivial``) would compile and pass at trust 3.
# Checked BEFORE running Lean: a candidate that does not even claim the spec's
# theorem is rejected without wasting a compile (per the PR #67 review).
_THEOREM_DECL_RE = re.compile(r"(?:^|\n)\s*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)")
# Bracket pairs that may nest in a Lean theorem signature (incl. Lean's anonymous
# constructor ``⟨ ⟩``). The statement ends at the proof-assignment ``:=`` at depth 0;
# a ``:=`` INSIDE a binder default (e.g. ``(x : Nat := 5)``) is at depth > 0 and must
# NOT truncate the statement (otherwise a trivial theorem sharing only the binder
# prefix could spoof a match — an FP=0 hole).
_OPENERS = "([{⟨"
_CLOSERS = ")]}⟩"


def _normalize_statement(text: str) -> str:
    """Collapse all whitespace so statements compare modulo formatting."""
    return re.sub(r"\s+", " ", text).strip()


def _statement_after_head(source: str, start: int) -> str:
    """Statement text from ``start`` (just past the theorem name) to the depth-0 ``:=``.

    Tracks bracket depth so a ``:=`` inside a binder default does not cut the statement
    short; falls back to the rest of ``source`` when there is no proof assignment (e.g.
    a bare statement spec with no ``:=``).
    """
    depth = 0
    i = start
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in _OPENERS:
            depth += 1
        elif ch in _CLOSERS:
            depth = max(0, depth - 1)
        elif depth == 0 and source.startswith(":=", i):
            return source[start:i]
        i += 1
    return source[start:]


def _blank_comments_and_strings(source: str) -> str:
    """Blank Lean comments (line ``-- …`` + nestable block ``/- … -/``) AND string
    literals, preserving newlines, so a theorem hidden inside a comment OR a string
    cannot spoof the preservation check.

    A single left-to-right pass tracks whether it is inside a line comment, a (nested)
    block comment, or a ``"…"`` string, so a ``"`` inside a comment and a ``--`` inside
    a string are each treated as ordinary content. Blanked characters become spaces
    (newlines kept, so line-start structure survives). This is used ONLY for the text
    scan — never for compilation, so it can never alter what Lean actually verifies.
    """
    res: list[str] = []
    i, n = 0, len(source)
    depth = 0  # block-comment nesting
    in_line = False  # line comment
    in_str = False  # string literal
    while i < n:
        ch = source[i]
        pair = source[i : i + 2]
        if in_line:
            res.append("\n" if ch == "\n" else " ")
            if ch == "\n":
                in_line = False
            i += 1
        elif depth > 0:
            if pair == "/-":
                depth += 1
                res.append("  ")
                i += 2
            elif pair == "-/":
                depth -= 1
                res.append("  ")
                i += 2
            else:
                res.append("\n" if ch == "\n" else " ")
                i += 1
        elif in_str:
            if ch == "\\" and i + 1 < n:  # escape: blank both chars (so \" is not an end)
                res.append("  ")
                i += 2
            elif ch == '"':
                in_str = False
                res.append(" ")
                i += 1
            else:
                res.append("\n" if ch == "\n" else " ")
                i += 1
        elif pair == "/-":
            depth += 1
            res.append("  ")
            i += 2
        elif pair == "--":
            in_line = True
            res.append("  ")
            i += 2
        elif ch == '"':
            in_str = True
            res.append(" ")
            i += 1
        else:
            res.append(ch)
            i += 1
    return "".join(res)


def _theorems_in(source: str) -> list[tuple[str, str]]:
    """Every top-level theorem/lemma in ``source`` as ``(name, normalized_statement)``.

    Comments AND string literals are blanked first so a theorem hidden in a ``-- …`` /
    ``/- … -/`` comment or a ``"…"`` string cannot spoof a match (an FP=0 hole). The
    blanking is text-scan-only and never touches what Lean compiles.
    """
    if not isinstance(source, str):
        return []
    scrubbed = _blank_comments_and_strings(source)
    return [
        (m.group(1), _normalize_statement(_statement_after_head(scrubbed, m.end())))
        for m in _THEOREM_DECL_RE.finditer(scrubbed)
    ]


def _expected_theorem(spec: ProblemSpec) -> tuple[str, str] | None:
    """The ``(name, statement)`` the candidate must preserve, taken from the spec.

    The real ingest path (``schema/ingest.py:load_minif2f_lean4``) writes the Lean
    theorem (``theorem <name> … : <prop>``) into ``problem_statement``. Returns
    ``None`` when no theorem is parseable (e.g. a generic placeholder spec), in which
    case identity cannot be enforced here.
    """
    thms = _theorems_in(spec.problem_statement)
    return thms[0] if thms else None


def _preserves_expected_theorem(proof: str, spec: ProblemSpec) -> bool:
    """True iff ``proof`` contains a theorem matching the spec's ``(name, statement)``.

    When the spec carries no parseable theorem the identity cannot be checked, and
    this returns ``True`` so a theorem-less spec is not falsely failed — the live
    ingest path always carries the theorem, so identity IS enforced there. (Wiring the
    per-problem theorem into the eval loader's generic base_spec is a follow-up so the
    offline gate enforces identity too.)
    """
    expected = _expected_theorem(spec)
    if expected is None:
        return True
    return expected in _theorems_in(proof)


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

        # #1 (FP=0, threat T-02-17): preserve the spec's theorem (name + statement)
        # BEFORE running Lean. A candidate that does not even claim the requested
        # theorem — a trivial substitute (``theorem evil : True := trivial``) or a
        # same-name-wrong-body (``theorem <real_name> : True := trivial``) — is a FAIL,
        # not a certification, and is rejected without wasting a compile.
        if spec is not None and not _preserves_expected_theorem(proof, spec):
            logger.warning(
                "FormalVerifier: candidate does not preserve the spec's theorem "
                "(name + statement) — refusing to compile/certify (statement_mismatch)."
            )
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.FORMAL,
                trust_level=_FORMAL_TRUST_LEVEL,
                verdict=Verdict.FAIL,
                score=0.0,
                false_positive_risk=_FP_RISK_ON_FAIL,
                details={"reason": "statement_mismatch"},
            )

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


# Max base64 characters written per ``exec`` call. Each chunk is its own execve, so
# this keeps every command well under MAX_ARG_STRLEN (Linux single-arg cap ~128 KiB);
# 32 KiB leaves wide margin while keeping the number of round-trips small.
_B64_CHUNK = 32768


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
            # #2: write the candidate proof WITHOUT a shell heredoc. A heredoc with a
            # fixed sentinel (``cat > f <<'APOLLO_EOF' … APOLLO_EOF``) is escapable: a
            # proof line equal to the sentinel ends the heredoc early and the remainder
            # runs as in-container shell (injection). Instead base64-encode the proof
            # and decode it in-container — the payload is pure ``[A-Za-z0-9+/=]`` (no
            # shell metacharacters, no newline, no quote), so no proof content can break
            # out of the command (threat T-02-21 hardening).
            #
            # The base64 is streamed in bounded CHUNKS, each its own ``exec`` (its own
            # ``execve``), so the per-command length stays well under ARG_MAX /
            # MAX_ARG_STRLEN regardless of proof size — no command-length ceiling. The
            # first chunk truncates (``>``) the temp file; later chunks append (``>>``).
            encoded = base64.b64encode(proof.encode("utf-8")).decode("ascii")
            b64_path = f"{self._proof_path}.b64"
            if not encoded:
                backend.exec(f"printf '%s' '' > {b64_path}")
            else:
                for offset in range(0, len(encoded), _B64_CHUNK):
                    piece = encoded[offset : offset + _B64_CHUNK]
                    redirect = ">" if offset == 0 else ">>"
                    backend.exec(f"printf '%s' '{piece}' {redirect} {b64_path}")
            # ``base64 -d < file`` (stdin) decodes portably; ``base64 -d FILE`` with a
            # positional path is GNU-only and errors on BSD/macOS base64.
            backend.exec(f"base64 -d < {b64_path} > {self._proof_path} && rm -f {b64_path}")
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
