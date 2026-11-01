"""Task-selection preflight tests for the HorizonMath verifier."""

from __future__ import annotations

import json
import shlex
import sys
import tempfile
import time
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.math.horizon_math.problem import UPSTREAM_REVISION
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.reasoning.verification.math.horizon_math import (
    HorizonMathEvaluationError,
    HorizonMathSetupError,
    HorizonMathVerifier,
    _raise_evaluator_infrastructure_failure,
)

_SAGE_TASKS = (
    "elliptic_curve_rank_30",
    "elliptic_curve_rank_torsion_z7z",
    "inverse_galois_m23",
    "inverse_galois_suzuki",
)


def _record(task_id: str, *, mode: str, output_type: str) -> dict[str, object]:
    return {
        "id": task_id,
        "prompt": f"Solve {task_id}.",
        "output_type": output_type,
        "domain": "number_theory",
        "evaluation_mode": mode,
        "solvability": 2,
        "source_url": f"https://example.test/{task_id}",
    }


@pytest.fixture
def upstream_root(tmp_path: Path) -> Path:
    root = tmp_path / "HorizonMath"
    data = root / "data"
    data.mkdir(parents=True)
    scripts = root / "scripts"
    scripts.mkdir()
    records = [
        _record("numeric_constant", mode="ground_truth_computable", output_type="constant"),
        _record("numeric_function", mode="ground_truth_computable", output_type="function"),
        _record("objective", mode="benchmark_best_known", output_type="construction"),
        _record("binary", mode="new_construction", output_type="construction"),
        _record(
            "lattice_packing_dim12",
            mode="benchmark_best_known",
            output_type="construction",
        ),
        *(
            _record(
                task_id,
                mode=(
                    "new_construction" if task_id.startswith("inverse_") else "benchmark_best_known"
                ),
                output_type="construction",
            )
            for task_id in _SAGE_TASKS
        ),
        _record("autocorr_upper", mode="benchmark_best_known", output_type="construction"),
    ]
    (data / "problems_full.json").write_text(json.dumps(records), encoding="utf-8")
    (data / "baselines.json").write_text("{}", encoding="utf-8")
    (scripts / "evaluate.py").write_text("import json\n", encoding="utf-8")
    return root


def _fake_sage_command(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_sage.py"
    script.write_text(body, encoding="utf-8")
    return shlex.join((sys.executable, str(script)))


def _fake_python_executable(tmp_path: Path, body: str) -> str:
    executable = tmp_path / "fake-python"
    executable.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    executable.chmod(0o755)
    return str(executable)


def _official_verifier(
    upstream_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    python_executable: str,
) -> HorizonMathVerifier:
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math.audit_git_checkout",
        lambda *_args, **_kwargs: True,
    )
    return HorizonMathVerifier(
        upstream_root,
        python_executable=python_executable,
        allow_unsafe_host_execution=True,
    )


def _request(task_id: str) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"verify-{task_id}",
        problem=f"Solve {task_id}.",
        candidate="def proposed_solution():\n    return 1\n",
        metadata={"task_id": task_id, "workflow_input_id": task_id},
    )


def test_preflight_accepts_exact_non_sage_task_and_rejects_unknown(
    upstream_root: Path,
) -> None:
    verifier = HorizonMathVerifier(upstream_root, evaluator=lambda **_: {})

    assert verifier.preflight("numeric_constant") is None
    with pytest.raises(ValueError, match="unknown HorizonMath task_id 'missing'"):
        verifier.preflight("missing")
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        verifier.preflight("  ")


def test_official_preflight_uses_configured_python_wrapper_without_candidate(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entrypoint = upstream_root / "scripts" / "evaluate.py"
    entrypoint.write_text(
        "import sys\nassert '--llm-output' not in sys.argv\n",
        encoding="utf-8",
    )
    wrapper = _fake_python_executable(
        tmp_path,
        """\
import subprocess
import sys

code = sys.argv[sys.argv.index("-c") + 1]
if "alphaapollo-horizon-math-evaluator-ready" in code:
    if "'mpmath'" not in code or "--llm-output" in sys.argv:
        raise SystemExit(8)
    print("alphaapollo-horizon-math-evaluator-ready")
    raise SystemExit(0)
completed = subprocess.run([sys.executable, *sys.argv[1:]], check=False)
raise SystemExit(completed.returncode)
""",
    )
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=wrapper,
    )

    assert verifier.preflight("numeric_constant") is None


@pytest.mark.parametrize(
    ("task_id", "missing_module"),
    (("numeric_constant", "mpmath"), ("objective", "networkx")),
)
def test_official_preflight_rejects_missing_generated_wrapper_dependency(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
    missing_module: str,
) -> None:
    python_executable = _fake_python_executable(
        tmp_path,
        f"""\
import sys

code = sys.argv[sys.argv.index("-c") + 1]
if {missing_module!r} not in code:
    raise SystemExit(8)
sys.stderr.write("ModuleNotFoundError: No module named {missing_module!r}\\n")
raise SystemExit(1)
""",
    )
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=python_executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight(task_id)

    message = str(captured.value)
    assert missing_module in message
    assert "python_executable" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_executes_mandatory_import(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_hook = tmp_path / "import-hook"
    import_hook.mkdir()
    (import_hook / "sitecustomize.py").write_text(
        """\
import sys


class BlockMpmath:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mpmath":
            raise ModuleNotFoundError("controlled missing evaluator dependency: mpmath")
        return None


sys.meta_path.insert(0, BlockMpmath())
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(import_hook))
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("numeric_constant")

    message = str(captured.value)
    assert "controlled missing evaluator dependency: mpmath" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_imports_selected_validator_before_candidate(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validators = upstream_root / "validators"
    validators.mkdir()
    (validators / "__init__.py").write_text("", encoding="utf-8")
    (validators / "autocorr_upper.py").write_text(
        "from scipy.signal import fftconvolve\n\n"
        "def validate(solution):\n"
        "    return fftconvolve(solution, solution)\n",
        encoding="utf-8",
    )
    import_root = tmp_path / "import-root"
    scipy = import_root / "scipy"
    scipy.mkdir(parents=True)
    (scipy / "__init__.py").write_text("", encoding="utf-8")
    (scipy / "signal.py").write_text("", encoding="utf-8")
    for module in ("mpmath", "networkx", "sympy"):
        (import_root / f"{module}.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(import_root))
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("autocorr_upper")

    message = str(captured.value)
    assert "fftconvolve" in message
    assert "autocorr_upper" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_rejects_validator_without_callable_validate(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validators = upstream_root / "validators"
    validators.mkdir()
    (validators / "__init__.py").write_text("", encoding="utf-8")
    (validators / "autocorr_upper.py").write_text("BROKEN = True\n", encoding="utf-8")
    import_root = tmp_path / "import-root"
    import_root.mkdir()
    for module in ("mpmath", "networkx", "sympy"):
        (import_root / f"{module}.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(import_root))
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("autocorr_upper")

    message = str(captured.value)
    assert "does not expose callable validate" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_rejects_unsupported_evaluator_python(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    available_modules = tmp_path / "available-modules"
    available_modules.mkdir()
    (available_modules / "mpmath.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(available_modules))
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math._EVALUATOR_MINIMUM_PYTHON",
        (sys.version_info.major + 1, 0),
    )
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("numeric_constant")

    message = str(captured.value)
    assert "HorizonMath requires Python" in message
    assert "python_executable" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_rejects_missing_python_before_candidate(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing-python"
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=str(missing),
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("numeric_constant")

    message = str(captured.value)
    assert "task 0 ('numeric_constant')" in message
    assert UPSTREAM_REVISION in message
    assert "python_executable" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_rejects_missing_startup_dependency(
    upstream_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (upstream_root / "scripts" / "evaluate.py").write_text(
        "import alphaapollo_missing_horizon_dependency\n",
        encoding="utf-8",
    )
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("numeric_constant")

    message = str(captured.value)
    assert "task 0 ('numeric_constant')" in message
    assert "official evaluator startup probe exited" in message
    assert "alphaapollo_missing_horizon_dependency" in message
    assert UPSTREAM_REVISION in message
    assert "python_executable" in message
    assert "no candidate was evaluated" in message


def test_official_preflight_rejects_wrapper_that_skips_probe(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapper = _fake_python_executable(tmp_path, "raise SystemExit(0)\n")
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=wrapper,
    )

    with pytest.raises(HorizonMathSetupError, match="did not execute the startup probe"):
        verifier.preflight("numeric_constant")


def test_official_preflight_times_out_and_reaps_startup_probe(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = tmp_path / "preflight-tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    (upstream_root / "scripts" / "evaluate.py").write_text(
        "import time\ntime.sleep(10)\n",
        encoding="utf-8",
    )
    verifier = _official_verifier(
        upstream_root,
        monkeypatch,
        python_executable=sys.executable,
    )
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math._EVALUATOR_PREFLIGHT_TIMEOUT_S",
        0.05,
    )

    started = time.monotonic()
    with pytest.raises(HorizonMathSetupError, match="within 0.1s") as captured:
        verifier.preflight("numeric_constant")
    assert time.monotonic() - started < 2
    assert UPSTREAM_REVISION in str(captured.value)
    assert "no candidate was evaluated" in str(captured.value)
    assert list(scratch.iterdir()) == []


def test_injected_evaluator_does_not_require_configured_python(
    upstream_root: Path,
    tmp_path: Path,
) -> None:
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        python_executable=str(tmp_path / "missing-python"),
    )

    assert verifier.preflight("numeric_constant") is None


@pytest.mark.parametrize(
    ("task_index", "task_id"),
    tuple(zip((35, 36, 96, 97), _SAGE_TASKS, strict=True)),
)
def test_sage_tasks_require_explicit_configuration(
    upstream_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_index: int,
    task_id: str,
) -> None:
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-must-not-be-used")
    verifier = HorizonMathVerifier(upstream_root, evaluator=lambda **_: {})

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight(task_id)

    message = str(captured.value)
    assert f"task {task_index}" in message
    assert task_id in message
    assert UPSTREAM_REVISION in message
    assert "sage_command" in message
    assert "no candidate was evaluated" in message


def test_preflight_executes_bounded_explicit_sage_probe_without_ambient_override(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-must-not-reach-probe")
    command = _fake_sage_command(
        tmp_path,
        """\
import os
import sys

if os.environ.get("SAGE_CMD"):
    raise SystemExit(9)
position = sys.argv.index("-c")
code = sys.argv[position + 1]
if "from sage.all import ZZ" not in code or "ZZ(2)" not in code:
    raise SystemExit(8)
print("alphaapollo-horizon-math-sage-ready")
""",
    )
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        sage_command=command,
    )

    for task_id in _SAGE_TASKS:
        assert verifier.preflight(task_id) is None

    assert verifier.preflight("numeric_constant") is None
    assert __import__("os").environ["SAGE_CMD"] == "ambient-sage-must-not-reach-probe"


def test_preflight_rejects_sage_command_that_does_not_execute_probe(
    upstream_root: Path,
    tmp_path: Path,
) -> None:
    command = _fake_sage_command(tmp_path, "raise SystemExit(0)\n")
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        sage_command=command,
    )

    with pytest.raises(HorizonMathSetupError, match="did not execute.*trivial probe"):
        verifier.preflight("inverse_galois_m23")


def test_preflight_rejects_plain_python_as_sage(
    upstream_root: Path,
) -> None:
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        sage_command=shlex.join((sys.executable, "-I")),
    )

    with pytest.raises(HorizonMathSetupError, match="failed a trivial probe"):
        verifier.preflight("inverse_galois_m23")


def test_preflight_times_out_and_reaps_sage_probe(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = _fake_sage_command(tmp_path, "import time\ntime.sleep(10)\n")
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        sage_command=command,
    )
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math._SAGE_PREFLIGHT_TIMEOUT_S", 0.05
    )

    started = time.monotonic()
    with pytest.raises(HorizonMathSetupError, match="within 0.1s"):
        verifier.preflight("inverse_galois_suzuki")
    assert time.monotonic() - started < 2


def test_verify_repeats_sage_preflight_before_calling_evaluator(upstream_root: Path) -> None:
    evaluator_called = False

    def evaluate(**_: object) -> dict[str, object]:
        nonlocal evaluator_called
        evaluator_called = True
        return {"valid": False}

    verifier = HorizonMathVerifier(upstream_root, evaluator=evaluate)

    with pytest.raises(HorizonMathSetupError, match="no candidate was evaluated"):
        verifier.verify(_request("inverse_galois_m23"))
    assert evaluator_called is False


def test_preflight_rechecks_pinned_source(upstream_root: Path) -> None:
    verifier = HorizonMathVerifier(upstream_root, evaluator=lambda **_: {})
    catalog = upstream_root / "data" / "problems_full.json"
    catalog.write_text(catalog.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(HorizonMathEvaluationError, match="changed after verifier creation"):
        verifier.preflight("numeric_constant")


def test_task_65_preflight_checks_evidenced_fpylll_dependencies(
    upstream_root: Path,
    tmp_path: Path,
) -> None:
    python_executable = _fake_python_executable(
        tmp_path,
        """\
import sys

code = sys.argv[sys.argv.index("-c") + 1]
if "import cysignals" not in code or "import fpylll" not in code:
    raise SystemExit(8)
print("alphaapollo-horizon-math-python-modules-ready")
""",
    )
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        python_executable=python_executable,
    )

    assert verifier.preflight("lattice_packing_dim12") is None


def test_task_65_missing_dependency_is_setup_failure(
    upstream_root: Path,
    tmp_path: Path,
) -> None:
    python_executable = _fake_python_executable(
        tmp_path,
        """\
import sys

sys.stderr.write("ModuleNotFoundError: No module named 'fpylll'\\n")
raise SystemExit(1)
""",
    )
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {},
        python_executable=python_executable,
    )

    with pytest.raises(HorizonMathSetupError) as captured:
        verifier.preflight("lattice_packing_dim12")
    message = str(captured.value)
    assert "task 65" in message
    assert "cysignals, fpylll" in message
    assert UPSTREAM_REVISION in message
    assert "python_executable" in message
    assert "no candidate was evaluated" in message


def test_verifier_routes_four_mechanisms_without_leaking_numeric_target_in_feedback(
    upstream_root: Path,
) -> None:
    expected_value = "private-target-value-must-not-enter-feedback"

    def evaluate(*, task_id: str, **_: object) -> dict[str, object]:
        results: dict[str, dict[str, object]] = {
            "numeric_constant": {
                "success": False,
                "matching_digits": 7,
                "expected_value": expected_value,
                "actual_value": "1.234567",
                "error_type": "comparison",
                "error_message": "Only 7 digits match",
            },
            "numeric_function": {
                "success": True,
                "matching_digits": 20,
                "expected_value": expected_value,
                "actual_value": "callable output",
                "error_type": None,
                "error_message": None,
            },
            "objective": {
                "problem_id": "objective",
                "valid": True,
                "validator_message": "valid but non-improving",
                "validator_metrics": {"ratio": 2.8},
                "baseline_comparison": {
                    "result": "below_baseline",
                    "achieved_value": 2.8,
                    "baseline_value": 2.5,
                    "direction": "minimize",
                },
                "error_type": None,
                "error_message": None,
            },
            "binary": {
                "problem_id": "binary",
                "valid": True,
                "validator_message": "exact witness verified",
                "error_type": None,
                "error_message": None,
            },
        }
        return results[task_id]

    verifier = HorizonMathVerifier(upstream_root, evaluator=evaluate)
    results = [
        verifier.verify(_request(task_id))
        for task_id in ("numeric_constant", "numeric_function", "objective", "binary")
    ]

    mechanisms = [
        result.details["evaluation_settings"]["verification_mechanism"] for result in results
    ]
    assert mechanisms == [
        "numeric_constant",
        "numeric_function",
        "objective",
        "binary",
    ]
    assert results[2].details["score"] == -2.8
    assert results[2].details["benchmark_success"] is False
    assert results[0].details["metrics"]["expected_value"] == expected_value
    assert all(expected_value not in result.feedback for result in results)


@pytest.mark.parametrize(
    ("error_type", "message"),
    (
        ("no_validator", "No validator found"),
        ("validation", "Validator import failed"),
        ("unexpected_new_error", "Unknown evaluator failure"),
    ),
)
def test_evaluator_infrastructure_failure_cannot_become_invalid_candidate_score(
    upstream_root: Path,
    error_type: str,
    message: str,
) -> None:
    def evaluate(**_: object) -> dict[str, object]:
        return {
            "problem_id": "objective",
            "valid": False,
            "validator_message": "",
            "validator_metrics": {},
            "baseline_comparison": None,
            "error_type": error_type,
            "error_message": message,
        }

    verifier = HorizonMathVerifier(upstream_root, evaluator=evaluate)

    with pytest.raises(HorizonMathEvaluationError, match="no candidate validity judgment or score"):
        verifier.verify(_request("objective"))


@pytest.mark.parametrize("error_type", ("extraction", "execution"))
def test_candidate_pipeline_error_is_not_reported_as_mathematical_invalidity(
    upstream_root: Path,
    error_type: str,
) -> None:
    def evaluate(**_: object) -> dict[str, object]:
        return {
            "success": False,
            "matching_digits": None,
            "error_type": error_type,
            "error_message": f"candidate {error_type} failed",
        }

    result = HorizonMathVerifier(upstream_root, evaluator=evaluate).verify(
        _request("numeric_constant")
    )

    assert result.verdict == "fail"
    assert result.details["raw_score"] == 0.0
    assert result.details["score"] is None
    assert f"CANDIDATE_ERROR[{error_type}]" in result.feedback
    assert "INVALID" not in result.feedback


def test_official_missing_sage_message_is_setup_failure_not_invalid_score(
    upstream_root: Path,
    tmp_path: Path,
) -> None:
    command = _fake_sage_command(
        tmp_path,
        """\
import sys

position = sys.argv.index("-c")
code = sys.argv[position + 1]
if "from sage.all import ZZ" not in code or "ZZ(2)" not in code:
    raise SystemExit(8)
print("alphaapollo-horizon-math-sage-ready")
""",
    )

    def evaluate(**_: object) -> dict[str, object]:
        return {
            "problem_id": "inverse_galois_m23",
            "valid": False,
            "validator_message": "SageMath not found. Install SageMath.",
            "error_type": None,
            "error_message": None,
        }

    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=evaluate,
        sage_command=command,
    )

    with pytest.raises(HorizonMathSetupError, match="official validator could not start SageMath"):
        verifier.verify(_request("inverse_galois_m23"))


@pytest.mark.parametrize(
    ("task_id", "validator_message"),
    (
        ("elliptic_curve_rank_30", "Computation timed out (1 hour)"),
        ("elliptic_curve_rank_torsion_z7z", "Execution error: child process failed"),
        ("inverse_galois_m23", "SageMath error: GAP backend unavailable"),
        ("inverse_galois_suzuki", "Unexpected output: process ended early"),
    ),
)
def test_known_sage_runtime_failures_are_not_mathematical_rejections(
    task_id: str,
    validator_message: str,
) -> None:
    result = {"error_type": None, "validator_message": validator_message}

    with pytest.raises(
        HorizonMathEvaluationError,
        match="no candidate validity judgment or score was produced",
    ):
        _raise_evaluator_infrastructure_failure(task_id, result)


def test_non_sage_validator_timeout_is_not_reclassified_by_sage_prefixes() -> None:
    result = {
        "error_type": None,
        "validator_message": "Petersen-subgraph check timed out after 20.0s; unable to certify",
    }

    assert _raise_evaluator_infrastructure_failure("turan_petersen", result) is None
