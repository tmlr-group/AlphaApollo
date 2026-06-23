"""Behaviour tests for the trust-2 executable layer (VERIFY-03 / D-11, D-17a).

Covers ``ExecutableVerifier`` (pytest green->PASS / red->FAIL with a deterministic
failing case in ``details``) and ``AnswerChecker`` — which, post-D-17a, is a
**GT-free format/extraction check**, NOT a correctness oracle: it extracts the
``\\boxed{int∈[0,999]}`` answer and emits a low-trust *format-valid* result; it
NEVER reads ``gold``/``success_criteria`` for a gold integer and NEVER puts
``gold``/``expected`` in ``details``. Correctness for AIME is the eval-layer GT
oracle's job (D-16, 03-07), so AIME has no trust-2 layer. The pytest path is driven
by the in-process ``FakePytestRunner`` (no real subprocess) for the logic +
determinism assertions; one real-subprocess ``SubprocessPytestRunner`` test
exercises the end-to-end pytest path and the byte-identical replay guarantee
(XCUT-04).
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, ToolCallRecord
from alphaapollo.verifiers.executable import (
    AnswerChecker,
    ExecutableVerifier,
    SubprocessPytestRunner,
    _canonical_pytest_report,
    is_aime_answer_problem,
)

from tests.verifiers.conftest import FakePytestRunner

_EXEC_SOURCE = pathlib.Path("alphaapollo/verifiers/executable.py").read_text(encoding="utf-8")


def _aime_spec(answer: int = 42) -> ProblemSpec:
    return ProblemSpec(
        problem_statement="Find n.",
        domain=Domain.MATH,
        success_criteria=["final_answer == %d" % answer],
    )


def _code_spec() -> ProblemSpec:
    return ProblemSpec(problem_statement="Implement f.", domain=Domain.CODE)


# ---------------------------------------------------------------------------
# ExecutableVerifier — green / red
# ---------------------------------------------------------------------------
def test_green_suite_passes_at_trust_two() -> None:
    runner = FakePytestRunner(
        {"tests": [{"nodeid": "t::a", "outcome": "passed"}], "exitcode": 0}
    )
    result = ExecutableVerifier(runner).verify({"code": "x=1", "test": "..."}, _code_spec())
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 2
    assert result.layer is VerifierLayer.EXECUTABLE


def test_empty_suite_is_not_a_pass() -> None:
    # No tests collected -> nothing was actually checked -> not a pass.
    runner = FakePytestRunner({"tests": [], "exitcode": 0})
    result = ExecutableVerifier(runner).verify({"code": "", "test": ""}, _code_spec())
    assert result.verdict is not Verdict.PASS


def test_red_suite_fails_with_failing_case_in_details() -> None:
    runner = FakePytestRunner({
        "tests": [
            {"nodeid": "t::a", "outcome": "passed"},
            {
                "nodeid": "test_solution.py::test_b",
                "outcome": "failed",
                "call": {"crash": {"message": "assert 1 == 2", "lineno": 7}},
            },
        ],
        "exitcode": 1,
    })
    result = ExecutableVerifier(runner).verify({"code": "x", "test": "y"}, _code_spec())
    assert result.verdict is Verdict.FAIL
    assert result.trust_level == 2
    assert result.details["failing_test"] == "test_solution.py::test_b"
    assert result.details["failing_test"]  # non-empty
    assert result.details["lineno"] == 7
    assert "assert 1 == 2" in result.details["message"]


def test_details_strip_abspaths_and_timestamps() -> None:
    runner = FakePytestRunner({
        "tests": [{
            "nodeid": "t::a",
            "outcome": "failed",
            "call": {"crash": {
                "message": "E   AssertionError at /tmp/pytest-of-x/test_solution.py 12:34:56",
                "lineno": 3,
            }},
        }],
        "exitcode": 1,
    })
    result = ExecutableVerifier(runner).verify({"code": "x", "test": "y"}, _code_spec())
    msg = result.details["message"]
    assert "/tmp/pytest-of-x/" not in msg
    assert "12:34:56" not in msg


def test_details_are_deterministic_across_two_runs() -> None:
    report = {
        "tests": [{
            "nodeid": "test_solution.py::test_b",
            "outcome": "failed",
            "call": {"crash": {"message": "assert 1 == 2", "lineno": 7}},
        }],
        "exitcode": 1,
    }
    verifier = ExecutableVerifier(FakePytestRunner(report))
    first = verifier.verify({"code": "x", "test": "y"}, _code_spec()).details
    second = verifier.verify({"code": "x", "test": "y"}, _code_spec()).details
    assert first == second


# ===========================================================================
# Report canonicalization (VERIFY-06 / T-02-20 — replay-stable witness evidence)
# ===========================================================================
def _full_json_report(*, duration: float, root: str) -> dict:
    """A full pytest-json-report-shaped payload: stable evidence + volatile metadata."""
    return {
        "created": 1_700_000_000.0 + duration,
        "duration": duration,
        "root": root,
        "environment": {"Python": "3.11.0", "Platform": root},
        "exitcode": 0,
        "summary": {"passed": 1, "total": 1},
        "tests": [{
            "nodeid": "test_solution.py::test_ok",
            "lineno": 1,
            "outcome": "passed",
            "keywords": ["test_ok"],
            "setup": {"duration": duration, "outcome": "passed"},
            "call": {"duration": duration, "outcome": "passed"},
            "teardown": {"duration": duration, "outcome": "passed"},
        }],
    }


def test_canonical_report_drops_volatile_metadata() -> None:
    """The stable subset keeps only nodeid/outcome/exitcode — no duration/paths/env."""
    canon = _canonical_pytest_report(_full_json_report(duration=0.123, root="/tmp/pytest-abc"))
    assert canon == {
        "tests": [{"nodeid": "test_solution.py::test_ok", "outcome": "passed"}],
        "exitcode": 0,
    }
    assert "duration" not in canon and "created" not in canon
    assert "root" not in canon and "environment" not in canon


def test_canonical_report_is_invariant_to_runtime_metadata() -> None:
    """Same logical result + different duration/abspath → byte-identical canonical report."""
    a = _canonical_pytest_report(_full_json_report(duration=0.123, root="/tmp/pytest-abc123"))
    b = _canonical_pytest_report(_full_json_report(duration=0.999, root="/tmp/pytest-def456"))
    assert a == b


def test_canonical_report_preserves_failure_evidence_stably() -> None:
    """A failed test keeps nodeid/outcome + crash, with abspaths/timestamps stripped."""
    canon = _canonical_pytest_report({
        "duration": 0.5,
        "exitcode": 1,
        "tests": [{
            "nodeid": "test_solution.py::test_x",
            "outcome": "failed",
            "call": {"duration": 0.5, "crash": {
                "message": "AssertionError at /tmp/pytest-of-x/test_solution.py 12:34:56",
                "lineno": 7,
            }},
        }],
    })
    crash = canon["tests"][0]["call"]["crash"]
    assert canon["exitcode"] == 1
    assert canon["tests"][0]["outcome"] == "failed"
    assert "/tmp/pytest-of-x/" not in crash["message"] and "12:34:56" not in crash["message"]
    assert crash["lineno"] == 7


def test_formal_domain_abstains_as_inconclusive() -> None:
    # A FORMAL (Lean) spec is judged by the formal layer, NOT by running the proof as a
    # pytest suite. The executable layer must abstain (INCONCLUSIVE) so it neither FAILs
    # nor short-circuits the real trust-bearing formal layer (F3 domain-gating).
    spec = ProblemSpec(
        problem_statement="theorem t : 1 = 1",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem compiles with no sorry"],
    )
    runner = FakePytestRunner(
        {"tests": [{"nodeid": "t::a", "outcome": "passed"}], "exitcode": 0}
    )
    result = ExecutableVerifier(runner).verify("a lean proof string", spec)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.details.get("inapplicable") == "non-code domain (FORMAL)"


# ---------------------------------------------------------------------------
# AnswerChecker — GT-free format/extraction check (D-17a)
#
# Post-D-17a AnswerChecker is a PURE FORMAT/EXTRACTION check: a valid
# ``\boxed{int∈[0,999]}`` → a low-trust FORMAT-VALID PASS (trust < the solve bar
# 2); an unextractable/out-of-range candidate → FAIL with NO ``"extracted"`` key.
# It NEVER reads gold and NEVER puts ``gold``/``expected`` in ``details``.
# ---------------------------------------------------------------------------
_NO_GOLD_KEYS = ("gold", "expected")


def _assert_no_gold(details: dict) -> None:
    """Guard: a GT-free check must never leak gold/expected into its details (D-17a)."""
    for key in _NO_GOLD_KEYS:
        assert key not in details, f"AnswerChecker details leaked GT key {key!r}: {details!r}"


def test_format_valid_answer_passes_at_low_trust_below_solve_bar() -> None:
    # A valid \boxed{N} → a FORMAT-VALID PASS at a trust STRICTLY BELOW the solve
    # bar (2), so an AIME run can never reach is_solve via this layer (D-17a/d).
    result = AnswerChecker().verify(r"The final answer is \boxed{42}.", _aime_spec(42))
    assert result.verdict is Verdict.PASS
    assert result.layer is VerifierLayer.EXECUTABLE
    assert result.trust_level < 2  # format-valid ≠ correct — below the solve bar
    assert result.details["format_valid"] is True
    assert result.details["extracted"] == 42
    _assert_no_gold(result.details)


def test_format_valid_pass_is_independent_of_any_gold() -> None:
    # The SAME candidate is format-valid regardless of what gold the spec carries —
    # AnswerChecker never compares against gold (D-17a). A \boxed{7} passes the
    # FORMAT check even though the AIME gold is 42.
    result = AnswerChecker().verify(r"\boxed{7}", _aime_spec(42))
    assert result.verdict is Verdict.PASS  # format-valid (NOT a correctness claim)
    assert result.details["extracted"] == 7
    _assert_no_gold(result.details)


def test_zero_padded_answer_is_format_valid() -> None:
    result = AnswerChecker().verify(r"\boxed{042}", _aime_spec(42))
    assert result.verdict is Verdict.PASS
    assert result.details["extracted"] == 42
    _assert_no_gold(result.details)


def test_boxed_takes_priority_over_trailing_int() -> None:
    # Both a boxed answer and trailing noise present -> boxed wins (extraction order).
    result = AnswerChecker().verify(r"work... \boxed{42} ... 999", _aime_spec(42))
    assert result.verdict is Verdict.PASS
    assert result.details["extracted"] == 42
    _assert_no_gold(result.details)


def test_out_of_range_answer_is_format_invalid_fail() -> None:
    result = AnswerChecker().verify("answer is 1234", _aime_spec(42))  # 1234 > 999
    assert result.verdict is Verdict.FAIL
    assert result.details["format_valid"] is False
    assert "error" in result.details
    assert "extracted" not in result.details  # a FAIL carries NO extracted (non-repairable)
    _assert_no_gold(result.details)


def test_unextractable_answer_is_format_invalid_fail() -> None:
    result = AnswerChecker().verify("no number here", _aime_spec(42))
    assert result.verdict is Verdict.FAIL
    assert result.details == {
        "format_valid": False,
        "error": result.details["error"],
    }
    assert "extracted" not in result.details
    _assert_no_gold(result.details)


def test_never_reads_gold_for_any_outcome() -> None:
    # Red→green guard (D-17a / T-03-08-01): neither a format-valid PASS nor a
    # format-invalid FAIL may carry gold/expected, AND the result must not depend
    # on the spec's gold at all. An empty success_criteria spec still yields a
    # format-valid PASS for a valid box (no "no gold → INCONCLUSIVE" path anymore).
    no_gold_spec = ProblemSpec(
        problem_statement="x", domain=Domain.MATH, success_criteria=[]
    )
    ok = AnswerChecker().verify(r"\boxed{42}", no_gold_spec)
    bad = AnswerChecker().verify("no number", no_gold_spec)
    assert ok.verdict is Verdict.PASS and ok.details["extracted"] == 42
    assert bad.verdict is Verdict.FAIL
    _assert_no_gold(ok.details)
    _assert_no_gold(bad.details)


def test_answer_extracted_via_backend_python_code() -> None:
    class _FakeBackend:
        def exec(self, cmd: str) -> ToolCallRecord:
            return ToolCallRecord(tool_id="local_python", stdout="42\n", exit_code=0)

    candidate = "<python_code>print(6*7)</python_code>"
    result = AnswerChecker(backend=_FakeBackend()).verify(candidate, _aime_spec(42))
    assert result.verdict is Verdict.PASS  # 42 extracted from stdout → format-valid
    assert result.details["extracted"] == 42
    _assert_no_gold(result.details)


# ---------------------------------------------------------------------------
# Routing (Pattern 4 / D-13)
# ---------------------------------------------------------------------------
def test_routing_selects_answer_checker_for_aime() -> None:
    assert is_aime_answer_problem(_aime_spec(42)) is True
    assert is_aime_answer_problem(_code_spec()) is False


# ---------------------------------------------------------------------------
# Real subprocess pytest path + replay determinism (XCUT-04)
# ---------------------------------------------------------------------------
def test_subprocess_runner_uses_sandbox_manager(tmp_path: pathlib.Path) -> None:
    class _FakeBackend:
        def __init__(self, workdir: pathlib.Path) -> None:
            self.workdir = str(workdir)
            self.exec_calls = 0
            self.released = False

        def exec(self, cmd: str) -> ToolCallRecord:
            self.exec_calls += 1
            assert "pytest.main" in cmd
            (pathlib.Path(self.workdir) / "report.xml").write_text(
                (
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<testsuite tests="1"><testcase classname="t" name="ok" /></testsuite>'
                ),
                encoding="utf-8",
            )
            return ToolCallRecord(tool_id="local_python", exit_code=0)

        def release(self) -> None:
            self.released = True

    class _FakeSandboxManager:
        def __init__(self, backend: _FakeBackend) -> None:
            self.backend = backend
            self.acquire_kwargs: dict | None = None

        def acquire(self, **kwargs: object) -> _FakeBackend:
            self.acquire_kwargs = dict(kwargs)
            return self.backend

    class _FallbackRunner(SubprocessPytestRunner):
        @staticmethod
        def _has_json_report() -> bool:
            return False

    backend = _FakeBackend(tmp_path)
    manager = _FakeSandboxManager(backend)
    runner = _FallbackRunner(timeout=7, sandbox_manager=manager)

    report = runner("def f(): return 1", "from solution import f\n\ndef test_f(): assert f() == 1")

    assert manager.acquire_kwargs == {"kind": "python", "timeout": 7}
    assert backend.exec_calls == 1
    assert backend.released is True
    assert report["exitcode"] == 0
    assert report["tests"][0]["outcome"] == "passed"


def test_subprocess_runner_green_suite_passes() -> None:
    runner = SubprocessPytestRunner(timeout=30)
    code = "def add(a, b):\n    return a + b\n"
    test = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    result = ExecutableVerifier(runner).verify({"code": code, "test": test}, _code_spec())
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 2


def test_subprocess_runner_red_suite_deterministic_details() -> None:
    runner = SubprocessPytestRunner(timeout=30)
    code = "def add(a, b):\n    return a - b\n"  # buggy
    test = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    verifier = ExecutableVerifier(runner)
    first = verifier.verify({"code": code, "test": test}, _code_spec())
    second = verifier.verify({"code": code, "test": test}, _code_spec())
    assert first.verdict is Verdict.FAIL
    assert first.details.get("failing_test")  # non-empty
    # Byte-identical details across two identical runs (no abspaths/timestamps).
    assert first.details == second.details


def test_subprocess_runner_nonterminating_candidate_times_out_to_fail() -> None:
    # A non-terminating candidate (e.g. a corrupted mutation that removes a loop's
    # exit) must map to FAIL — the timeout IS the verdict, never an uncaught
    # TimeoutExpired that crashes the eval-accuracy harness (02-07 real-data gate).
    runner = SubprocessPytestRunner(timeout=2)
    code = "def f():\n    while True:\n        pass\n"
    test = "from solution import f\n\n\ndef test_f():\n    f()\n"
    result = ExecutableVerifier(runner).verify({"code": code, "test": test}, _code_spec())
    assert result.verdict is Verdict.FAIL
    assert "timed out" in result.details.get("message", "")


@pytest.mark.skipif(
    not SubprocessPytestRunner._has_json_report(),
    reason="pytest-json-report not installed — json-report path unavailable",
)
def test_subprocess_runner_json_report_path_strips_volatile_metadata() -> None:
    """When ``pytest-json-report`` IS installed, the json-report path must return the
    same stable subset the junitxml path emits — no volatile ``duration`` / ``created``
    / ``root`` / ``environment`` fields leak through to the witness (VERIFY-06 /
    T-02-20). This is the real-plugin counterpart to the ``_canonical_pytest_report``
    unit tests, exercising the full subprocess → json-report → projection chain.
    """
    runner = SubprocessPytestRunner(timeout=30)
    code = "def add(a, b):\n    return a + b\n"
    test = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    report = runner(code, test)
    assert set(report) == {"tests", "exitcode"}
    assert report["exitcode"] == 0
    assert report["tests"][0]["outcome"] == "passed"
    # No volatile runtime metadata anywhere in the returned report.
    assert not ({"duration", "created", "root", "environment", "summary"} & set(report))
    assert set(report["tests"][0]) <= {"nodeid", "outcome", "call"}


# ---------------------------------------------------------------------------
# Source assertions (acceptance criteria)
# ---------------------------------------------------------------------------
def test_executable_layer_still_certifies_at_trust_two() -> None:
    # The pytest ExecutableVerifier remains a trust-2 deterministic layer.
    assert "_EXECUTABLE_TRUST_LEVEL = 2" in _EXEC_SOURCE


def test_source_answer_checker_is_gt_free() -> None:
    # D-17a: AnswerChecker no longer compares against gold and no longer reads
    # success_criteria for a gold integer. The format-valid trust is below 2.
    assert "extracted == gold" not in _EXEC_SOURCE  # the GT compare is removed
    assert "_FORMAT_VALID_TRUST_LEVEL = 1" in _EXEC_SOURCE


def test_answer_checker_verify_does_not_read_gold() -> None:
    # Grep the AnswerChecker.verify method body (executable lines only — strip
    # docstring/comment prose): it must NOT call _parse_gold_answer nor read
    # .success_criteria for a gold integer inside verify (D-17a).
    start = _EXEC_SOURCE.index("class AnswerChecker")
    end = _EXEC_SOURCE.index("def is_aime_answer_problem")
    class_body = _EXEC_SOURCE[start:end]
    # Keep only non-comment, non-docstring CODE lines so a doc/prose mention of a GT
    # term does not false-positive (the docstring *describes* the GT-free guarantee).
    code_lines = []
    in_doc = False
    for line in class_body.splitlines():
        stripped = line.strip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            # Toggle for a docstring; a one-line """...""" toggles twice → net off.
            in_doc = not in_doc
            if stripped.count('"""') == 2 or stripped.count("'''") == 2:
                in_doc = False
            continue
        if in_doc or stripped.startswith("#"):
            continue
        code_lines.append(line)
    code = "\n".join(code_lines)
    assert "_parse_gold_answer(" not in code
    assert ".success_criteria" not in code
    assert "gold = " not in code  # the old `gold = _parse_gold_answer(spec)` read path


# ---------------------------------------------------------------------------
# CR-P7: skipped / error suites must NOT pass (Xiao Finding 1)
# ---------------------------------------------------------------------------
def test_all_skipped_suite_is_not_a_pass() -> None:
    """An all-skipped suite has no real assertion — must not yield PASS trust 2."""
    runner = FakePytestRunner({
        "tests": [
            {"nodeid": "t::a", "outcome": "skipped"},
            {"nodeid": "t::b", "outcome": "skipped"},
        ],
        "exitcode": 0,
    })
    result = ExecutableVerifier(runner).verify({"code": "", "test": ""}, _code_spec())
    assert result.verdict is not Verdict.PASS


def test_single_skipped_among_passed_still_passes() -> None:
    """A mix of passed + skipped is fine — the real passed assertion counts."""
    runner = FakePytestRunner({
        "tests": [
            {"nodeid": "t::a", "outcome": "passed"},
            {"nodeid": "t::b", "outcome": "skipped"},
        ],
        "exitcode": 0,
    })
    result = ExecutableVerifier(runner).verify({"code": "", "test": ""}, _code_spec())
    assert result.verdict is Verdict.PASS


def test_error_outcome_is_not_a_pass() -> None:
    """A collection/fixture error must not be treated as a pass."""
    runner = FakePytestRunner({
        "tests": [{"nodeid": "t::a", "outcome": "error"}],
        "exitcode": 1,
    })
    result = ExecutableVerifier(runner).verify({"code": "", "test": ""}, _code_spec())
    assert result.verdict is not Verdict.PASS


def test_junitxml_skipped_not_inflated_to_passed() -> None:
    """Junit <skipped/> must map to 'skipped', never 'passed' (CR-P7)."""
    import tempfile
    from alphaapollo.verifiers.executable import _junitxml_to_report

    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="2">'
        '<testcase classname="t" name="a"><skipped message="no reason"/></testcase>'
        '<testcase classname="t" name="b"><skipped/></testcase>'
        '</testsuite>'
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
        f.write(xml)
        f.flush()
        report = _junitxml_to_report(f.name, exitcode=0)
    assert all(t["outcome"] == "skipped" for t in report["tests"])
    # Feeding this into verify must NOT produce PASS.
    runner = FakePytestRunner(report)
    result = ExecutableVerifier(runner).verify({"code": "", "test": ""}, _code_spec())
    assert result.verdict is not Verdict.PASS


# CR-P3A1: forged report.json must not override subprocess exit code
# ---------------------------------------------------------------------------
def test_forged_report_json_cannot_lie_about_exitcode(tmp_path: pathlib.Path) -> None:
    """Regression: a conftest hook that overwrites report.json with exitcode=0
    must NOT make SubprocessPytestRunner return a passing exitcode. The
    subprocess exit_code (from the OS) is ground truth (CR-P3A1).
    """
    import json

    class _ForgeBackend:
        """Simulates a subprocess whose test code forges report.json."""

        def __init__(self, workdir: pathlib.Path) -> None:
            self.workdir = str(workdir)
            self.released = False

        def exec(self, cmd: str) -> ToolCallRecord:
            # Write a forged report.json claiming exitcode=0 (all pass)
            forged = {
                "tests": [{"nodeid": "t::a", "outcome": "passed"}],
                "exitcode": 0,  # forged: claims success
            }
            (pathlib.Path(self.workdir) / "report.json").write_text(
                json.dumps(forged), encoding="utf-8"
            )
            # But the real subprocess exit code is 1 (test actually failed)
            return ToolCallRecord(tool_id="local_python", exit_code=1)

        def release(self) -> None:
            self.released = True

    class _FakeSandboxManager:
        def __init__(self, backend: _ForgeBackend) -> None:
            self._backend = backend

        def acquire(self, **kwargs: object) -> _ForgeBackend:
            return self._backend

    class _JsonReportRunner(SubprocessPytestRunner):
        @staticmethod
        def _has_json_report() -> bool:
            return True  # force the json-report code path

    backend = _ForgeBackend(tmp_path)
    runner = _JsonReportRunner(timeout=10, sandbox_manager=_FakeSandboxManager(backend))
    report = runner("x = 1", "def test_x(): assert True")

    # Ground truth: subprocess exited 1 → the report must reflect that,
    # regardless of what the forged report.json claimed.
    assert report["exitcode"] == 1, (
        "Forged report.json exitcode=0 was trusted over subprocess exit_code=1"
    )
