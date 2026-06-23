"""Behaviour tests for the trust-2 executable layer (VERIFY-03 / D-11).

Covers ``ExecutableVerifier`` (pytest green->PASS / red->FAIL with a deterministic
failing case in ``details``) and ``AnswerChecker`` (AIME exact-match, NOT
containment). The pytest path is driven by the in-process ``FakePytestRunner`` (no
real subprocess) for the logic + determinism assertions; one real-subprocess
``SubprocessPytestRunner`` test exercises the end-to-end pytest path and the
byte-identical replay guarantee (XCUT-04).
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
# AnswerChecker — AIME exact match (D-11)
# ---------------------------------------------------------------------------
def test_correct_answer_passes_at_trust_two() -> None:
    result = AnswerChecker().verify("The final answer is 42.", _aime_spec(42))
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 2
    assert result.layer is VerifierLayer.EXECUTABLE


def test_zero_padded_answer_passes() -> None:
    # 042 == gold 42 (int parse).
    result = AnswerChecker().verify(r"\boxed{042}", _aime_spec(42))
    assert result.verdict is Verdict.PASS


def test_wrong_answer_fails() -> None:
    result = AnswerChecker().verify("The answer is 7.", _aime_spec(42))
    assert result.verdict is Verdict.FAIL


def test_exact_match_not_containment() -> None:
    # The analog's bug: "142" must NOT pass gold 42 (containment would wrongly pass).
    result = AnswerChecker().verify(r"\boxed{142}", _aime_spec(42))
    assert result.verdict is Verdict.FAIL


def test_boxed_takes_priority_over_trailing_int() -> None:
    # Both a boxed answer and trailing noise present -> boxed wins.
    result = AnswerChecker().verify(r"work... \boxed{42} ... 999", _aime_spec(42))
    assert result.verdict is Verdict.PASS


def test_out_of_range_answer_fails_not_raises() -> None:
    result = AnswerChecker().verify("answer is 1234", _aime_spec(42))
    assert result.verdict is Verdict.FAIL  # 1234 outside 0..999


def test_unextractable_answer_fails_not_raises() -> None:
    result = AnswerChecker().verify("no number here", _aime_spec(42))
    assert result.verdict is Verdict.FAIL


def test_no_gold_criterion_is_inconclusive() -> None:
    spec = ProblemSpec(problem_statement="x", domain=Domain.MATH, success_criteria=[])
    result = AnswerChecker().verify("42", spec)
    assert result.verdict is Verdict.INCONCLUSIVE


def test_answer_computed_via_backend_python_code() -> None:
    class _FakeBackend:
        def exec(self, cmd: str) -> ToolCallRecord:
            return ToolCallRecord(tool_id="local_python", stdout="42\n", exit_code=0)

    candidate = "<python_code>print(6*7)</python_code>"
    result = AnswerChecker(backend=_FakeBackend()).verify(candidate, _aime_spec(42))
    assert result.verdict is Verdict.PASS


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
def test_source_certifies_at_trust_two() -> None:
    assert "trust_level=_EXECUTABLE_TRUST_LEVEL" in _EXEC_SOURCE
    assert "_EXECUTABLE_TRUST_LEVEL = 2" in _EXEC_SOURCE


def test_source_uses_exact_match_not_containment() -> None:
    assert "extracted == gold" in _EXEC_SOURCE  # exact match
    assert " in stdout" not in _EXEC_SOURCE  # NOT containment over stdout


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
