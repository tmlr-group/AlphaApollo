"""The trust-2 deterministic executable layer: ``ExecutableVerifier`` + ``AnswerChecker``.

This is the cheap *trust-bearing* layer (VERIFY-03 / D-11). Unlike the soft weak
layer, both verifiers here are **deterministic** — they run a real pytest/HumanEval
suite or do an exact integer match — so they CANNOT pass a wrong solution. They are
therefore allowed to certify at ``trust_level == 2`` (the FP=0 contributor,
threat T-02-14).

``ExecutableVerifier`` (pytest / HumanEval, VERIFY-03)
    Runs a candidate ``code + test`` pair through an injectable ``PytestRunner``
    (the seam from ``verifiers/base.py``; tests inject ``FakePytestRunner``, prod =
    :class:`SubprocessPytestRunner` through the hardened ``SandboxManager`` local
    backend).
    A green suite -> ``PASS`` trust 2; a red suite -> ``FAIL`` with the FIRST failing
    case parsed into ``result.details`` as a STABLE subset only
    (``{"failing_test", "message", "lineno"}``, abspaths/timestamps stripped, sorted
    keys) so two identical runs produce byte-identical ``details`` (XCUT-04 /
    threat T-02-15).

``AnswerChecker`` (AIME format/extraction — D-17a, GT-FREE)
    Post-D-17a this is a **pure format/extraction check**, NOT a correctness oracle.
    It extracts the integer answer (validated ``0..999``) from the candidate
    (optionally executing embedded ``<python_code>`` in the ``LocalSubprocessBackend``
    to compute it) and emits a **low-trust FORMAT-VALID** result. It NEVER reads
    ``gold``/``success_criteria`` for a gold integer and NEVER puts ``gold``/``expected``
    in ``details`` — that source-level GT removal is the PRIMARY ground-truth defense
    (T-03-08-01), superseding D-15's consumer-side white-list (which survives as
    defense-in-depth). Because its trust is strictly BELOW the solve bar (2),
    **AIME has no trust-2 layer**, so a ``VerifierGraph`` run over an AIME spec can
    never report ``is_solve`` (D-17a/d). Correctness for AIME is the eval-layer GT
    oracle's job (D-16, 03-07); the weak-judge's structured step feedback is the
    GT-free revise signal.

Routing (Pattern 4 / D-13): a ``ProblemSpec`` with ``domain == MATH`` and a
``final_answer == N`` success-criterion still routes to ``AnswerChecker`` (the
FORMAT-check slot); everything else uses the pytest path. (The routing predicate
``is_aime_answer_problem`` reads ``success_criteria`` only to DETECT an AIME spec —
``AnswerChecker.verify`` itself never reads gold.)

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; no field added to the frozen ``VerifierResult``.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.base import PytestRunner

logger = logging.getLogger(__name__)

# The pytest ExecutableVerifier is deterministic -> allowed to certify at trust 2 (D-11).
_EXECUTABLE_TRUST_LEVEL = 2

# D-17a: AnswerChecker is a GT-free FORMAT/EXTRACTION check, NOT a correctness
# oracle. A format-valid candidate is pinned STRICTLY BELOW the solve bar (2 — see
# graph._SOLVE_TRUST_BAR) so an AIME run can NEVER reach is_solve via this layer:
# format-valid ≠ correct. Correctness is the eval-layer GT oracle's job (D-16, 03-07).
_FORMAT_VALID_TRUST_LEVEL = 1

# A format-valid extraction is only a format signal, never a correctness claim, so
# its FP risk carries a non-zero floor (it must never be trusted as a solve).
_FP_RISK_ON_FORMAT_VALID = 0.8

# Deterministic checks: a green pass carries near-zero FP risk; a fail is certain.
_FP_RISK_ON_PASS = 0.02
_FP_RISK_ON_FAIL = 0.0

# AIME answers are integers in the inclusive range 0..999 (ingest constraint).
_AIME_MIN_ANSWER = 0
_AIME_MAX_ANSWER = 999

# Routing key written by schema/ingest.py for AIME (success_criteria "final_answer == N").
_FINAL_ANSWER_RE = re.compile(r"final_answer\s*==\s*(-?\d+)")

# Candidate answer-extraction patterns (most specific first). \boxed{N} and an
# explicit "answer is N" take priority over a bare trailing integer.
_BOXED_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")
_ANSWER_PHRASE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|=|:)?\s*(-?\d+)", re.IGNORECASE
)
_PYTHON_CODE_RE = re.compile(r"<python_code>(.*?)</python_code>", re.DOTALL)
_TRAILING_INT_RE = re.compile(r"(-?\d+)\s*\Z")


class AnswerExtractionError(Exception):
    """Raised internally when no valid 0..999 integer can be extracted (caught here)."""


# ===========================================================================
# Stable failing-case extraction (XCUT-04 / Pitfall 4)
# ===========================================================================
def _strip_volatile(message: str) -> str:
    """Strip absolute paths and timestamps so the parsed message replays identically.

    Absolute paths (``/tmp/pytest-of-.../t.py``) and ISO/clock timestamps are the
    two volatile fields that break byte-identical replay (threat T-02-15). Replace
    absolute path prefixes and any HH:MM:SS clock with stable placeholders.
    """
    if not message:
        return ""
    # Drop absolute path directories, keeping only the basename of any /a/b/c.py.
    no_paths = re.sub(r"(/[^\s:'\"]+/)+(?=[^/\s:'\"]+)", "", message)
    # Drop clock timestamps (HH:MM:SS[.ffffff]).
    no_clock = re.sub(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "<ts>", no_paths)
    return no_clock


def _first_failure_details(report: dict[str, Any]) -> dict[str, Any]:
    """Parse the FIRST failing test into a stable, deterministic ``details`` subset.

    Returns ``{"failing_test", "message", "lineno"}`` only (no abspaths/timestamps),
    so two identical runs produce byte-identical details (XCUT-04). Empty dict if
    no failing test is present.
    """
    for test in report.get("tests", []):
        if test.get("outcome") == "failed":
            call = test.get("call", {}) or {}
            crash = call.get("crash", {}) or {}
            return {
                "failing_test": test.get("nodeid", ""),
                "lineno": crash.get("lineno"),
                "message": _strip_volatile(str(crash.get("message", ""))),
            }
    return {}


def _canonical_pytest_report(report: dict[str, Any]) -> dict[str, Any]:
    """Project a pytest report onto the STABLE, replay-invariant evidence subset.

    The ``--json-report`` path returns the FULL ``pytest-json-report`` payload, which
    carries volatile runtime metadata (``created`` / ``duration``, an absolute
    ``root``, an ``environment`` block, per-phase ``setup``/``call``/``teardown``
    durations). Those fields break byte-identical witness replay (VERIFY-06 stable
    hash / threat T-02-20): two logically identical passes would otherwise hash to
    different sha256s. Reduce the report to exactly the same shape the stdlib
    ``--junitxml`` fallback already emits — ``{"tests": [{"nodeid", "outcome",
    "call": {"crash": {...}}}], "exitcode"}`` with messages stripped of
    abspaths/timestamps — so BOTH runner paths yield identical, environment-
    independent evidence (the ``PytestRunner`` stable-subset contract). The
    ``ExecutableVerifier`` reads only ``outcome`` / ``exitcode`` / ``call.crash`` so
    the verdict is unchanged; only the volatile metadata is dropped.
    """
    tests: list[dict[str, Any]] = []
    for test in report.get("tests", []) or []:
        nodeid = test.get("nodeid", "")
        outcome = test.get("outcome", "")
        if outcome == "passed":
            tests.append({"nodeid": nodeid, "outcome": "passed"})
            continue
        call = test.get("call", {}) or {}
        crash = call.get("crash", {}) or {}
        tests.append({
            "nodeid": nodeid,
            "outcome": outcome,
            "call": {"crash": {
                "message": _strip_volatile(str(crash.get("message", ""))),
                "lineno": crash.get("lineno"),
            }},
        })
    return {"tests": tests, "exitcode": report.get("exitcode", 0)}


# ===========================================================================
# ExecutableVerifier (VERIFY-03)
# ===========================================================================
class ExecutableVerifier:
    """Trust-2 pytest/HumanEval verifier over an injectable ``PytestRunner`` (VERIFY-03).

    ``verify(candidate, spec)`` expects ``candidate`` to be a ``{"code", "test"}``
    mapping (or an object exposing ``.code`` / ``.test``). It runs the pytest suite,
    maps an all-green report to ``PASS`` trust 2 and any failure to ``FAIL`` with the
    first failing case in ``result.details`` (deterministic subset).
    """

    def __init__(self, runner: PytestRunner) -> None:
        self._runner = runner

    @staticmethod
    def _code_and_test(candidate: Any) -> tuple[str, str]:
        if isinstance(candidate, dict):
            return str(candidate.get("code", "")), str(candidate.get("test", ""))
        code = getattr(candidate, "code", "")
        test = getattr(candidate, "test", "")
        return str(code), str(test)

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Run the candidate's pytest suite and judge it at trust 2 (VERIFY-03)."""
        # Domain-gating: a FORMAL (Lean) problem is judged by the formal layer, NOT
        # by running the candidate proof as a pytest suite. Vote INCONCLUSIVE so the
        # fixed graph ordering still runs this slot, but it never FAILs/short-circuits
        # the real trust-bearing (formal) layer. ``spec is None`` means "unrouted"
        # (direct-runner use) → judge normally.
        if spec is not None and spec.domain is Domain.FORMAL:
            return VerifierResult(
                verifier_id="executable",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=_EXECUTABLE_TRUST_LEVEL,
                verdict=Verdict.INCONCLUSIVE,
                score=0.0,
                false_positive_risk=0.0,
                details={"inapplicable": "non-code domain (FORMAL)"},
            )
        code, test = self._code_and_test(candidate)
        report = self._runner(code, test)

        tests = report.get("tests", [])
        any_passed = any(t.get("outcome") == "passed" for t in tests)
        any_bad = any(t.get("outcome") in ("failed", "error") for t in tests)
        # CR-P7: require at least one real "passed" — an all-skipped suite is not a pass.
        green = any_passed and not any_bad and report.get("exitcode", 0) == 0

        if green:
            return VerifierResult(
                verifier_id="executable",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=_EXECUTABLE_TRUST_LEVEL,
                verdict=Verdict.PASS,
                score=1.0,
                false_positive_risk=_FP_RISK_ON_PASS,
                details={"tests_run": len(tests)},
            )

        details = _first_failure_details(report)
        return VerifierResult(
            verifier_id="executable",
            layer=VerifierLayer.EXECUTABLE,
            trust_level=_EXECUTABLE_TRUST_LEVEL,
            verdict=Verdict.FAIL,
            score=0.0,
            false_positive_risk=_FP_RISK_ON_FAIL,
            details=details,
        )


# ===========================================================================
# AnswerChecker (AIME exact-match, D-11)
# ===========================================================================
def _extract_python_code(text: str) -> str | None:
    """Extract the last ``<python_code>...</python_code>`` block (mirrors the analog)."""
    matches = _PYTHON_CODE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def _extract_aime_answer(text: str) -> int:
    """Extract the AIME integer answer (validated ``0..999``) from candidate text.

    Tries ``\\boxed{N}`` -> an explicit "answer is N" phrase -> a bare trailing
    integer, in that order. Raises ``AnswerExtractionError`` if nothing in range is
    found (caught by the caller -> FAIL, never a crash).
    """
    if not isinstance(text, str) or not text.strip():
        raise AnswerExtractionError("empty candidate")

    for pattern in (_BOXED_RE, _ANSWER_PHRASE_RE, _TRAILING_INT_RE):
        match = pattern.search(text)
        if match:
            value = int(match.group(1))
            if _AIME_MIN_ANSWER <= value <= _AIME_MAX_ANSWER:
                return value
            raise AnswerExtractionError(
                "extracted %d outside AIME range 0..999" % value
            )
    raise AnswerExtractionError("no integer answer found")


def _parse_gold_answer(spec: ProblemSpec) -> int | None:
    """Parse the gold integer from ``success_criteria`` (``final_answer == N``)."""
    for criterion in spec.success_criteria:
        match = _FINAL_ANSWER_RE.search(criterion)
        if match:
            return int(match.group(1))
    return None


class AnswerChecker:
    """GT-free AIME format/extraction check (D-17a) — the executable-slot FORMAT check.

    ``verify(candidate, spec)`` extracts the candidate integer (optionally executing
    embedded ``<python_code>`` in the injected ``LocalSubprocessBackend`` to compute
    it) and emits a **low-trust FORMAT-VALID** result — it does NOT compare against
    gold. A valid ``\\boxed{int∈[0,999]}`` → ``PASS`` at ``_FORMAT_VALID_TRUST_LEVEL``
    (strictly below the solve bar 2), ``details={"extracted": N, "format_valid": True}``
    (NO ``gold``/``expected``). An unextractable / out-of-range candidate → ``FAIL``,
    ``details={"format_valid": False, "error": ...}`` (NO ``"extracted"`` — so this
    FAIL is structurally NON-repairable, see ``graph._is_repairable_fail``).

    This is the PRIMARY ground-truth defense (D-17a / T-03-08-01): ``verify`` NEVER
    reads ``spec.success_criteria`` for a gold integer and NEVER calls
    ``_parse_gold_answer``. Format-valid ≠ correct: AIME correctness is decided by the
    eval-layer GT oracle (D-16, 03-07), and because this layer's trust is below 2 the
    graph can never report ``is_solve`` for an AIME spec (D-17a/d).

    ``backend`` is an optional ``SandboxManager``-acquired ``LocalSubprocessBackend``
    used only when the candidate carries a ``<python_code>`` block whose stdout is
    the answer; pure-text candidates need no sandbox.
    """

    def __init__(self, backend: Any | None = None) -> None:
        self._backend = backend

    def _answer_from_candidate(self, candidate: Any) -> int:
        text = candidate if isinstance(candidate, str) else str(candidate)
        # If the candidate carries runnable Python AND a backend is wired, execute it
        # and read the integer from stdout; otherwise extract from the text directly.
        code = _extract_python_code(text)
        if code is not None and self._backend is not None:
            record = self._backend.exec(code)
            if record.exit_code == 0 and record.stdout.strip():
                return _extract_aime_answer(record.stdout)
            raise AnswerExtractionError(
                "solution code did not produce an answer (exit=%d)" % record.exit_code
            )
        return _extract_aime_answer(text)

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Format/extraction-check the candidate's AIME integer (GT-FREE — D-17a).

        NEVER reads gold: ``spec`` is accepted for interface uniformity but its
        ``success_criteria`` is NOT consulted for a gold integer. A valid extraction
        → a low-trust FORMAT-VALID ``PASS`` (below the solve bar 2); an unextractable
        / out-of-range candidate → a ``FAIL`` carrying no ``"extracted"`` key.
        """
        try:
            extracted = self._answer_from_candidate(candidate)
        except AnswerExtractionError as exc:
            # Format-invalid: NO "extracted" key (stays non-repairable), NO gold.
            return VerifierResult(
                verifier_id="answer_checker",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=_FORMAT_VALID_TRUST_LEVEL,
                verdict=Verdict.FAIL,
                score=0.0,
                false_positive_risk=_FP_RISK_ON_FAIL,
                details={"format_valid": False, "error": str(exc)},
            )

        # Format-valid: a single canonical integer in 0..999 was extracted. This is
        # a FORMAT signal at a trust BELOW the solve bar — never a correctness claim,
        # never reads gold (D-17a).
        return VerifierResult(
            verifier_id="answer_checker",
            layer=VerifierLayer.EXECUTABLE,
            trust_level=_FORMAT_VALID_TRUST_LEVEL,
            verdict=Verdict.PASS,
            score=1.0,
            false_positive_risk=_FP_RISK_ON_FORMAT_VALID,
            details={"extracted": extracted, "format_valid": True},
        )


# ===========================================================================
# Routing (Pattern 4 / D-13)
# ===========================================================================
def is_aime_answer_problem(spec: ProblemSpec) -> bool:
    """True when ``spec`` routes to ``AnswerChecker`` (MATH + ``final_answer == N``)."""
    return spec.domain is Domain.MATH and _parse_gold_answer(spec) is not None


# ===========================================================================
# Production PytestRunner (subprocess over the hardened LocalSubprocessBackend)
# ===========================================================================
class SubprocessPytestRunner:
    """Production ``PytestRunner``: runs pytest in a subprocess and parses a report.

    Prefers ``pytest --json-report``. When ``pytest-json-report`` is not installed it
    falls back to the stdlib ``--junitxml`` + ``xml.etree`` parse. Both paths return
    the SAME stable ``{"tests": [{"nodeid", "outcome", "call": {...}}], "exitcode"}``
    shape the ``ExecutableVerifier`` consumes — the json-report payload is projected
    through ``_canonical_pytest_report`` to drop volatile runtime metadata
    (``duration`` / ``created`` / abspaths / ``environment``), so the report (and the
    witness hash derived from it) is replay-invariant regardless of whether
    ``pytest-json-report`` is installed (VERIFY-06 / T-02-20). No package install is
    required (RESEARCH A5 fallback). The pytest process is launched through the hardened
    ``SandboxManager`` local backend, inheriting its clean env + rlimit + fresh cwd
    + timeout boundary (threat T-02-16).
    """

    def __init__(self, *, timeout: int = 30, sandbox_manager: Any | None = None) -> None:
        self._timeout = timeout
        if sandbox_manager is None:
            from alphaapollo.execution.sandbox_manager import SandboxManager

            sandbox_manager = SandboxManager()
        self._sandbox_manager = sandbox_manager

    @staticmethod
    def _has_json_report() -> bool:
        import importlib.util

        return importlib.util.find_spec("pytest_jsonreport") is not None

    def __call__(self, code: str, test: str) -> dict[str, Any]:
        """Run ``test`` against ``code`` via pytest and return the parsed report dict."""
        import json
        import pathlib

        backend = self._sandbox_manager.acquire(kind="python", timeout=self._timeout)
        try:
            workdir = pathlib.Path(backend.workdir)
            code_path = workdir / "solution.py"
            test_path = workdir / "test_solution.py"
            code_path.write_text(code, encoding="utf-8")
            test_path.write_text(test, encoding="utf-8")

            if self._has_json_report():
                report_path = workdir / "report.json"
                record = backend.exec(_pytest_harness([
                    str(test_path),
                    "-q",
                    "--json-report",
                    "--json-report-file=%s" % report_path,
                ]))
                if _record_timed_out(record):
                    return _timeout_report(self._timeout)
                if not report_path.exists():
                    return _runner_error_report(record)
                try:
                    raw = json.loads(report_path.read_text(encoding="utf-8"))
                    raw["exitcode"] = record.exit_code  # CR-P3A1: subprocess exit code is ground truth; forged report.json cannot lie about outcome
                except json.JSONDecodeError:
                    return _runner_error_report(record)
                # Project the full pytest-json-report payload onto the stable subset
                # so the witness hash is replay-invariant (VERIFY-06 / T-02-20) and
                # both runner paths return the same shape.
                return _canonical_pytest_report(raw)

            # stdlib fallback: --junitxml parsed into the same stable shape.
            xml_path = workdir / "report.xml"
            record = backend.exec(_pytest_harness([
                str(test_path),
                "-q",
                "--junitxml=%s" % xml_path,
            ]))
            if _record_timed_out(record):
                return _timeout_report(self._timeout)
            return _junitxml_to_report(str(xml_path), record.exit_code)
        finally:
            backend.release()


def _pytest_harness(args: list[str]) -> str:
    """Python source run inside the sandbox to execute pytest in-process."""
    return (
        "from __future__ import annotations\n"
        "import pytest\n"
        "raise SystemExit(pytest.main(%r))\n" % args
    )


def _record_timed_out(record: Any) -> bool:
    """True when the sandbox backend reports its timeout boundary fired."""
    message = "%s\n%s" % (
        getattr(record, "stdout", ""),
        getattr(record, "stderr", ""),
    )
    lower = message.lower()
    return (
        getattr(record, "exit_code", 0) != 0
        and ("timeout" in lower or "timed out" in lower)
    )


def _runner_error_report(record: Any) -> dict[str, Any]:
    """Stable fail report when pytest exits/crashes before producing a report file."""
    message = (
        getattr(record, "stderr", "")
        or getattr(record, "stdout", "")
        or "pytest runner exited with code %s" % getattr(record, "exit_code", "unknown")
    )
    return {
        "tests": [{
            "nodeid": "pytest::runner_error",
            "outcome": "failed",
            "call": {"crash": {
                "message": _strip_volatile(str(message)),
                "lineno": None,
            }},
        }],
        "exitcode": getattr(record, "exit_code", -1),
    }


def _timeout_report(timeout: int) -> dict[str, Any]:
    """A stable report representing a pytest timeout (non-terminating candidate → FAIL).

    Matches the ``{"tests": [...], "exitcode": ...}`` shape with one failed test so
    ``ExecutableVerifier.verify`` maps it to ``Verdict.FAIL`` and
    ``_first_failure_details`` extracts a clean message (XCUT-04 deterministic).
    """
    return {
        "tests": [{
            "nodeid": "pytest::timeout",
            "outcome": "failed",
            "call": {"crash": {
                "message": f"pytest timed out after {timeout}s (non-terminating candidate)",
                "lineno": None,
            }},
        }],
        "exitcode": -1,
    }


def _junitxml_to_report(xml_path: str, exitcode: int) -> dict[str, Any]:
    """Parse a junitxml file into the stable ``{"tests": [...], "exitcode": ...}`` shape."""
    import xml.etree.ElementTree as ET  # noqa: N817 — stdlib alias

    try:
        root = ET.parse(xml_path).getroot()  # noqa: S314 — self-produced junit xml
    except (OSError, ET.ParseError):
        return {"tests": [], "exitcode": exitcode}

    tests: list[dict[str, Any]] = []
    for case in root.iter("testcase"):
        nodeid = "%s::%s" % (case.get("classname", ""), case.get("name", ""))
        failure = case.find("failure")
        error = case.find("error")
        problem = failure if failure is not None else error
        if problem is not None:
            tests.append({
                "nodeid": nodeid,
                "outcome": "failed",
                "call": {"crash": {"message": problem.get("message", ""), "lineno": None}},
            })
        elif case.find("skipped") is not None:
            # CR-P7: <skipped/> must NOT inflate to "passed".
            tests.append({"nodeid": nodeid, "outcome": "skipped"})
        else:
            tests.append({"nodeid": nodeid, "outcome": "passed"})
    return {"tests": tests, "exitcode": exitcode}


__all__ = [
    "ExecutableVerifier",
    "AnswerChecker",
    "SubprocessPytestRunner",
    "is_aime_answer_problem",
]
