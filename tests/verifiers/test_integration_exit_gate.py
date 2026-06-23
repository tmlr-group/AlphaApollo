"""PHASES.md Phase 1 exit-gate integration test (VERIFY-07, real backends).

Unlike the GPU/Docker-free fake-backed suites, this exercises the REAL trust-bearing
paths end-to-end:

  - one real DeepSeek-Prover-V2 miniF2F gold proof compiles in the pinned
    ``alphaapollo-lean:v4.24.0`` image → ``FormalVerifier`` PASS at trust 3 with a
    retrievable witness; each of the 3 guaranteed-wrong corruption schemes
    (``sorry`` / ``wrong_tactic`` / ``syntax_error``) → FAIL.
  - one real HumanEval gold solution passes its pytest ``check`` → ``ExecutableVerifier``
    PASS at trust 2 with a retrievable witness; a wrong copy → FAIL.

The two **formal** tests are marked ``lean``/``docker`` so they run outside the quick
suite (``pytest -m "lean or docker"``) and skip cleanly when the Docker daemon or the
pinned image is unavailable, so the GPU-free gate is never blocked. The two
**executable** tests use a real pytest subprocess only (no Docker), so they are
unmarked and DO run in the quick suite; they skip when the vendored HumanEval data is
absent.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import pathlib
import random

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.execution.sandbox_manager import SandboxManager
from alphaapollo.schema.enums import Domain, Verdict
from alphaapollo.schema.models import ProblemSpec
from alphaapollo.verifiers.executable import ExecutableVerifier, SubprocessPytestRunner
from alphaapollo.verifiers.formal import DockerLeanRunner, FormalVerifier
from alphaapollo.verifiers.fp_risk import WitnessWriter

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_GOLD_DIR = _ROOT / "data" / "verifier_gold"
_LEAN_IMAGE = "alphaapollo-lean:v4.24.0"


# ---------------------------------------------------------------------------
# Availability guards — skip (never fail) when Docker / the image are absent
# ---------------------------------------------------------------------------
def _docker_image_available() -> bool:
    try:
        import docker  # noqa: PLC0415 — optional, probed at runtime
    except Exception:
        return False
    try:
        client = docker.from_env()
        client.ping()
        client.images.get(_LEAN_IMAGE)
    except Exception:
        return False
    return True


_NO_IMAGE = not _docker_image_available()
_skip_lean = pytest.mark.skipif(_NO_IMAGE, reason=f"{_LEAN_IMAGE} / docker unavailable")


def _formal_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_statement="miniF2F formal verification",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem compiles with no sorry"],
    )


def _code_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_statement="HumanEval executable verification",
        domain=Domain.CODE,
        success_criteria=["pytest suite passes"],
    )


def _first_gold_proof() -> tuple[str, str]:
    files = sorted((_GOLD_DIR / "formal" / "gold").glob("*.lean"))
    if not files:
        pytest.skip("no formal gold proofs present (run the Task-3 build)")
    return files[0].stem, files[0].read_text(encoding="utf-8")


def _humaneval_record(task_id: str = "HumanEval/0") -> dict:
    gz = _GOLD_DIR / "humaneval" / "HumanEval.jsonl.gz"
    if not gz.exists():
        pytest.skip("vendored HumanEval data absent")
    with gzip.open(gz, "rt") as handle:
        for line in handle:
            if line.strip():
                rec = json.loads(line)
                if str(rec["task_id"]) == task_id:
                    return rec
    pytest.skip(f"{task_id} not found in HumanEval")
    raise AssertionError("unreachable")


# ===========================================================================
# Formal exit gate — real Lean image, trust 3, retrievable witness
# ===========================================================================
@pytest.mark.lean
@pytest.mark.docker
@_skip_lean
def test_real_lean_gold_proof_passes_trust_three_with_witness(tmp_path: pathlib.Path) -> None:
    name, proof = _first_gold_proof()
    store = ArtifactStore(tmp_path / "store")
    verifier = FormalVerifier(DockerLeanRunner(SandboxManager()), witness_writer=WitnessWriter(store))

    result = verifier.verify(proof, _formal_spec())

    assert result.verdict is Verdict.PASS, f"{name} should compile in-image"
    assert result.trust_level == 3
    assert result.false_positive_risk == 0.0
    # Witness is retrievable and carries the proof source (VERIFY-06 / D-09).
    assert result.witness is not None and result.witness.hash
    payload = json.loads(store.get(result.witness).decode("utf-8"))
    assert payload["proof"] == proof
    assert payload["compile_log"]["exit_code"] == 0


def _formal_mutations() -> dict:
    """Load the REAL guaranteed-wrong mutation fns from ``build_datasets.py``.

    The integration test must reject the *same* corruptions that feed the FP=0
    headline gate — not hand-rolled lookalikes. We import ``_FORMAL_MUTATIONS``
    (``sorry`` / ``wrong_tactic`` / ``syntax_error``) straight from the generator so
    there is a single source of truth; each is structurally invalid regardless of the
    statement, so it is guaranteed ``verdict = FAIL``. The module is stdlib-only and
    guarded by ``if __name__ == "__main__"``, so importing it has no side effects.
    """
    path = _GOLD_DIR / "build_datasets.py"
    spec = importlib.util.spec_from_file_location("verifier_gold_build_datasets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module._FORMAL_MUTATIONS)


@pytest.mark.lean
@pytest.mark.docker
@_skip_lean
@pytest.mark.parametrize("kind", ["sorry", "wrong_tactic", "syntax_error"])
def test_real_lean_corrupted_proof_fails(kind: str) -> None:
    """Each of the 3 guaranteed-wrong formal corruption schemes → FAIL (FP=0).

    The gate's FP=0 invariant relies on ALL three schemes being rejected, not just
    ``sorry``; this parametrizes over the real ``_FORMAL_MUTATIONS`` so every scheme
    is re-verified through the real ``FormalVerifier`` + Lean image.
    """
    _name, proof = _first_gold_proof()
    mutate = _formal_mutations()[kind]
    corrupted = mutate(proof, random.Random(0))
    verifier = FormalVerifier(DockerLeanRunner(SandboxManager()))

    result = verifier.verify(corrupted, _formal_spec())

    assert result.verdict is Verdict.FAIL, f"{kind} corruption must FAIL (no false positive)"


# ===========================================================================
# Executable exit gate — real pytest, trust 2, retrievable witness
# ===========================================================================
def _build_check_module(record: dict) -> str:
    # The check module is driven entirely by the record's official ``test`` + the
    # ``entry_point`` resolved from the imported ``solution`` module. Correctness of
    # the candidate is exercised via ``solution.py`` (the ``code`` written separately),
    # not via this module, so no solution body is needed here.
    return (
        "from solution import *  # noqa: F401,F403\n"
        f"{record['test']}\n\n\n"
        "def test_humaneval():\n"
        "    import solution as _m\n"
        f"    check(getattr(_m, {record['entry_point']!r}))\n"
    )


def test_real_pytest_gold_passes_trust_two_with_witness(tmp_path: pathlib.Path) -> None:
    record = _humaneval_record()
    code = record["prompt"] + record["canonical_solution"]
    test = _build_check_module(record)
    store = ArtifactStore(tmp_path / "store")
    runner = SubprocessPytestRunner()

    result = ExecutableVerifier(runner).verify({"code": code, "test": test}, _code_spec())
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 2

    # The pytest report is a retrievable executable witness (VERIFY-06).
    report = runner(code, test)
    ref = WitnessWriter(store).write_executable_witness(code=code, test=test, report=report)
    payload = json.loads(store.get(ref).decode("utf-8"))
    assert payload["kind"] == "executable_witness"
    assert payload["report"]["exitcode"] == 0


def test_real_pytest_wrong_solution_fails() -> None:
    record = _humaneval_record()
    # A deliberately wrong body: return a constant of the wrong type.
    wrong_body = "    return None\n"
    code = record["prompt"] + wrong_body
    test = _build_check_module(record)

    result = ExecutableVerifier(SubprocessPytestRunner()).verify(
        {"code": code, "test": test}, _code_spec()
    )
    assert result.verdict is Verdict.FAIL


if __name__ == "__main__":  # pragma: no cover - runnable-script entrypoint
    raise SystemExit(pytest.main([__file__, "-v", "-m", "lean or docker"]))
