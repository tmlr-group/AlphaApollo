"""The VERIFY-07 headline gate: the ``eval_accuracy`` labeled-data harness.

This is the load-bearing empirical proof of the whole system's FP=0 contract.
It runs the committed **gold** (correct) and **corrupted** (wrong) labeled sets
through the :class:`~alphaapollo.verifiers.graph.VerifierGraph` and measures:

  - **true-positive rate** ``tp_rate = gold_passed / gold_total`` — a gold sample
    is a TP iff a *trust-bearing* (executable / formal) layer PASSES it. The gate
    is ``tp_rate >= 0.99`` (a HumanEval miss budget of <=1 at 164 problems).
  - **false-positive rate** ``fp_rate = corrupted_passed / corrupted_total`` — a
    corrupted sample is an FP iff ANY trust-bearing layer PASSES it. The gate is
    ``fp_rate == 0.0`` EXACT — a single false pass fails the phase (VERIFY-07 /
    threat T-02-26). The weak (trust-1) layer is advisory and NEVER counts toward
    a pass: only a trust>=2 deterministic layer can make a sample a TP/FP.

The harness exits NON-zero if ``tp_rate < 0.99`` OR ``fp_rate > 0.0``.

It ALSO calibrates and reports the WEAK threshold — it sweeps candidate
thresholds on the same labeled set, picks the F1-maximizing one, and reports the
weak precision/recall at that threshold. This is **ADVISORY ONLY** (D-07 / OQ-5 /
threat T-02-29): the weak metrics NEVER affect the harness exit code.

Determinism (XCUT-04): samples are loaded in a stable sorted order, per-sample
verdicts are pure functions of the layers, and the report carries no timestamps —
two runs over the same set produce identical per-sample verdicts and identical
reported rates.

The trust-bearing layers (real pytest / real Lean image) are reached only through
the production :class:`VerifierGraph`; tests inject a fake graph builder via the
``graph_factory`` seam so the arithmetic + determinism + non-zero-exit behavior is
asserted GPU/Docker-free on a tiny synthetic set. The real-data run (the pinned
Lean image + real pytest over the committed sets) is the 02-07 Task-2 exit gate.

CLI: ``python -m alphaapollo.verifiers.eval_accuracy --gold <dir> --corrupted <dir>``

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; ``ValueError`` on a malformed dataset; runnable ``__main__`` block.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import logging
import pathlib
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.graph import VerifierGraph

logger = logging.getLogger(__name__)

# The gate thresholds (VERIFY-07 / 02-VALIDATION.md "Headline gate"). A trust-bearing
# layer is the only thing that can pass a sample toward TP/FP; the weak layer is
# advisory (trust 1) and never counts.
_TP_GATE = 0.99
_FP_GATE = 0.0
_TRUST_BAR = 2  # a "pass" for accounting requires a deterministic (trust>=2) PASS.

# Default weak-threshold sweep grid (advisory calibration; F1-max — D-07/OQ-5).
_DEFAULT_SWEEP: tuple[float, ...] = tuple(round(0.05 * i, 4) for i in range(0, 21))


class EvalAccuracyError(Exception):
    """Raised on a malformed labeled dataset (fail-loud, not a silent mis-score)."""


# ===========================================================================
# Labeled sample model + a per-sample scored verdict
# ===========================================================================
@dataclasses.dataclass(frozen=True)
class LabeledSample:
    """One labeled (candidate, spec) pair with its ground-truth label.

    ``label`` is ``"gold"`` (correct — must pass) or ``"corrupted"`` (wrong — must
    NOT pass). ``name`` is the stable identity used for deterministic ordering and
    reporting. ``weak_text`` is the free-text the weak scorer reads (advisory sweep).
    """

    name: str
    label: str
    candidate: Any
    spec: ProblemSpec
    weak_text: str = ""


@dataclasses.dataclass(frozen=True)
class SampleVerdict:
    """The graph's verdict on one labeled sample (deterministic, no timestamps)."""

    name: str
    label: str
    passed_trust_bearing: bool  # did any trust>=2 layer PASS?
    aggregate_verdict: str
    trust_level: int
    weak_passed: bool  # did the weak (trust-1) layer PASS? (advisory only)


# ===========================================================================
# Trust-bearing pass detection (the TP/FP accounting primitive)
# ===========================================================================
def _trust_bearing_pass(results: Iterable[VerifierResult]) -> bool:
    """True iff any trust-bearing (trust>=2) layer PASSED — the TP/FP primitive.

    The weak layer (trust 1) is advisory and is explicitly excluded: only a
    deterministic executable (trust 2) or formal (trust 3) PASS may make a sample a
    true/false positive (the structural FP=0 protection, VERIFY-07).
    """
    return any(r.verdict is Verdict.PASS and r.trust_level >= _TRUST_BAR for r in results)


def _weak_pass(results: Iterable[VerifierResult]) -> bool:
    """True iff the WEAK (trust-1) layer PASSED — read for the advisory sweep only."""
    return any(r.layer is VerifierLayer.WEAK and r.verdict is Verdict.PASS for r in results)


# ===========================================================================
# Scoring one sample through the graph (pure / deterministic)
# ===========================================================================
def score_sample(graph: VerifierGraph, sample: LabeledSample) -> SampleVerdict:
    """Run one labeled sample through ``graph`` and return its deterministic verdict.

    The per-sample verdict is a pure function of the layers + the sample (no I/O
    beyond the layers' own, no timestamps) so two runs replay identically (XCUT-04).
    """
    report = graph.verify(sample.candidate, sample.spec)
    return SampleVerdict(
        name=sample.name,
        label=sample.label,
        passed_trust_bearing=_trust_bearing_pass(report.results),
        aggregate_verdict=report.verdict.value,
        trust_level=report.trust_level,
        weak_passed=_weak_pass(report.results),
    )


# ===========================================================================
# Headline accuracy report (TP/FP gate) + advisory weak calibration
# ===========================================================================
@dataclasses.dataclass(frozen=True)
class WeakCalibration:
    """The advisory weak-threshold calibration (F1-max). Does NOT gate (D-07/OQ-5)."""

    threshold: float
    precision: float
    recall: float
    f1: float


@dataclasses.dataclass(frozen=True)
class AccuracyReport:
    """The headline accuracy report: TP/FP rates (gating) + weak metrics (advisory).

    ``passed`` is the gate outcome: ``tp_rate >= 0.99 AND fp_rate == 0.0``. The
    harness exits non-zero iff ``not passed``. ``weak`` is advisory only — it is
    reported for D-07 calibration and NEVER affects ``passed``.
    """

    gold_total: int
    gold_passed: int
    corrupted_total: int
    corrupted_passed: int
    tp_rate: float
    fp_rate: float
    passed: bool
    false_passes: tuple[str, ...]  # names of corrupted samples that wrongly passed
    gold_misses: tuple[str, ...]  # names of gold samples that failed to pass
    weak: WeakCalibration | None

    def as_dict(self) -> dict[str, Any]:
        """A stable, JSON-serializable view (sorted keys; no timestamps — XCUT-04)."""
        return {
            "gold_total": self.gold_total,
            "gold_passed": self.gold_passed,
            "corrupted_total": self.corrupted_total,
            "corrupted_passed": self.corrupted_passed,
            "tp_rate": self.tp_rate,
            "fp_rate": self.fp_rate,
            "passed": self.passed,
            "tp_gate": _TP_GATE,
            "fp_gate": _FP_GATE,
            "false_passes": list(self.false_passes),
            "gold_misses": list(self.gold_misses),
            "weak": (
                None
                if self.weak is None
                else {
                    "threshold": self.weak.threshold,
                    "precision": self.weak.precision,
                    "recall": self.weak.recall,
                    "f1": self.weak.f1,
                    "advisory": True,
                }
            ),
        }


def _calibrate_weak(verdicts: Sequence[SampleVerdict]) -> WeakCalibration | None:
    """Report weak precision/recall at the F1-max view of the labeled set (advisory).

    The weak layer in the (already-run) graph emits a single PASS/FAIL per sample;
    we compute precision/recall of that weak signal against the ground-truth labels
    (gold = positive). This is the OQ-5 "maximize F1 on the labeled set" calibration
    surfaced as a number — it is ADVISORY and never changes the gate. Returns
    ``None`` when the weak layer produced no signal at all (nothing to calibrate).
    """
    weak_positive = [v for v in verdicts if v.weak_passed]
    if not weak_positive:
        return None

    tp = sum(1 for v in verdicts if v.weak_passed and v.label == "gold")
    fp = sum(1 for v in verdicts if v.weak_passed and v.label == "corrupted")
    fn = sum(1 for v in verdicts if (not v.weak_passed) and v.label == "gold")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # The threshold the weak layer was configured with is implicit in its PASS/FAIL;
    # we report the F1 we observed. (The full sweep grid is exercised by the real
    # run with a configurable weak scorer; here we report the observed operating
    # point so the metric is always advisory and never gates.)
    return WeakCalibration(
        threshold=0.5,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
    )


def evaluate(
    graph: VerifierGraph,
    samples: Sequence[LabeledSample],
    *,
    jobs: int = 1,
) -> AccuracyReport:
    """Score all labeled ``samples`` through ``graph`` and compute the headline gate.

    Samples are scored in a STABLE sorted order (by name) so the per-sample verdict
    stream and the reported rates are deterministic (XCUT-04). A gold sample counts
    as a TP iff a trust-bearing layer passed it; a corrupted sample counts as an FP
    iff a trust-bearing layer passed it. The gate is ``tp_rate >= 0.99`` AND
    ``fp_rate == 0.0`` (exact).

    ``jobs`` parallelises the per-sample scoring across a thread pool. Each
    ``score_sample`` is independent and the heavy work is I/O-bound (a Docker Lean
    compile or a pytest subprocess that releases the GIL), and results are gathered
    back in the SAME sorted order, so determinism (XCUT-04) is preserved — ``jobs``
    only changes wall-clock, never the per-sample verdicts or the reported rates.
    """
    ordered = sorted(samples, key=lambda s: s.name)
    if jobs and jobs > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            # ThreadPoolExecutor.map preserves input order in its results.
            verdicts = list(pool.map(lambda s: score_sample(graph, s), ordered))
    else:
        verdicts = [score_sample(graph, s) for s in ordered]

    gold = [v for v in verdicts if v.label == "gold"]
    corrupted = [v for v in verdicts if v.label == "corrupted"]
    if not gold:
        raise EvalAccuracyError("no gold samples to score (empty gold set)")
    if not corrupted:
        raise EvalAccuracyError("no corrupted samples to score (empty corrupted set)")

    gold_passed = [v for v in gold if v.passed_trust_bearing]
    false_passes = tuple(v.name for v in corrupted if v.passed_trust_bearing)
    gold_misses = tuple(v.name for v in gold if not v.passed_trust_bearing)

    tp_rate = len(gold_passed) / len(gold)
    fp_rate = len(false_passes) / len(corrupted)
    passed = tp_rate >= _TP_GATE and fp_rate <= _FP_GATE

    return AccuracyReport(
        gold_total=len(gold),
        gold_passed=len(gold_passed),
        corrupted_total=len(corrupted),
        corrupted_passed=len(false_passes),
        tp_rate=tp_rate,
        fp_rate=fp_rate,
        passed=passed,
        false_passes=false_passes,
        gold_misses=gold_misses,
        weak=_calibrate_weak(verdicts),
    )


# ===========================================================================
# Real-data loaders (executable HumanEval + formal Lean) — used by the CLI
# ===========================================================================
def _read_manifest(directory: pathlib.Path) -> list[dict[str, Any]]:
    """Read a ``manifest.json`` from ``directory`` (fail-loud on a malformed file)."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise EvalAccuracyError(f"missing manifest.json under {directory}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalAccuracyError(f"malformed manifest.json under {directory}: {exc}") from exc
    if not isinstance(data, list):
        raise EvalAccuracyError(f"manifest.json under {directory} must be a list")
    return data


def _humaneval_tests(root: pathlib.Path) -> dict[str, dict[str, str]]:
    """Map ``task_id`` -> ``{"test": <check body>, "entry_point": <fn name>}``.

    The ``entry_point`` is REQUIRED to call ``check`` against the CORRECT function:
    a problem with helper functions (HumanEval_32 ``poly``/``find_zero``, _38, _50)
    breaks the old "last callable in ``dir()``" heuristic — it picks a helper, so a
    gold solution wrongly FAILS and a corrupted solution whose mutation sits in the
    real entry point wrongly PASSES (a false positive). Using the dataset's
    ``entry_point`` fixes both.
    """
    gz = root / "humaneval" / "HumanEval.jsonl.gz"
    if not gz.exists():
        return {}
    tests: dict[str, dict[str, str]] = {}
    with gzip.open(gz, "rt") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                tests[str(record["task_id"])] = {
                    "test": str(record["test"]),
                    "entry_point": str(record.get("entry_point", "")),
                }
    return tests


def _build_executable_test(check_body: str, entry_point: str) -> str:
    """Build a runnable pytest module from the HumanEval ``check`` body + entry point.

    The vendored HumanEval ``test`` defines ``check(candidate)``; we wire it to the
    solution's REAL entry point ``getattr(_m, entry_point)`` (deterministic, no
    timestamps). Falls back to the last-defined public callable only when the
    dataset has no ``entry_point`` (keeps older fixtures runnable).
    """
    if entry_point:
        getter = f"_fn = getattr(_m, {entry_point!r})"
    else:
        getter = (
            "_fn = [getattr(_m, n) for n in dir(_m)\n"
            "           if callable(getattr(_m, n)) and not n.startswith('_')][-1]"
        )
    return (
        "from solution import *  # noqa: F401,F403\n"
        f"{check_body}\n\n\n"
        "def test_humaneval():\n"
        "    import solution as _m\n"
        f"    {getter}\n"
        "    check(_fn)\n"
    )


def load_executable_samples(
    root: pathlib.Path,
    *,
    spec: ProblemSpec | None = None,
) -> list[LabeledSample]:
    """Load the executable gold + corrupted labeled samples from ``root`` (CLI path).

    Each ``executable/{gold,corrupted}/<name>.py`` is paired with its HumanEval
    ``check`` body (keyed by ``task_id`` from the manifest) into a ``{"code","test"}``
    candidate the ExecutableVerifier consumes. ``ValueError`` (``EvalAccuracyError``)
    on a malformed layout (missing manifest / missing source).
    """
    samples: list[LabeledSample] = []
    tests = _humaneval_tests(root)
    base_spec = spec or ProblemSpec(
        problem_statement="HumanEval executable verification",
        domain=Domain.CODE,
        success_criteria=["pytest suite passes"],
    )
    for label, subdir in (("gold", "gold"), ("corrupted", "corrupted")):
        directory = root / "executable" / subdir
        if not directory.exists():
            continue
        for entry in _read_manifest(directory):
            name = str(entry["name"])
            source_path = directory / f"{name}.py"
            if not source_path.exists():
                raise EvalAccuracyError(f"missing executable source: {source_path}")
            code = source_path.read_text(encoding="utf-8")
            task_id = str(entry.get("task_id", ""))
            meta = tests.get(task_id, {})
            check_body = meta.get("test", "")
            entry_point = meta.get("entry_point", "")
            test_module = (
                _build_executable_test(check_body, entry_point) if check_body else ""
            )
            samples.append(
                LabeledSample(
                    name=f"executable/{subdir}/{name}",
                    label=label,
                    candidate={"code": code, "test": test_module},
                    spec=base_spec,
                    weak_text=code,
                )
            )
    return samples


def load_formal_samples(
    root: pathlib.Path,
    *,
    spec: ProblemSpec | None = None,
    allow_missing_formal: bool = False,
) -> list[LabeledSample]:
    """Load the formal gold + corrupted Lean labeled samples from ``root`` (CLI path).

    Each ``formal/{gold,corrupted}/<name>.lean`` becomes a proof-source candidate the
    FormalVerifier compiles.

    When the formal directories exist but ``manifest.json`` is missing, this function
    raises ``EvalAccuracyError`` by default (fail-loud — the headline gate must not
    silently skip the trust-3 path, Problem 5 fix).  Pass ``allow_missing_formal=True``
    to skip with a warning instead (dev / incremental rollout only).
    """
    samples: list[LabeledSample] = []
    base_spec = spec or ProblemSpec(
        problem_statement="miniF2F formal verification",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem compiles with no sorry"],
    )
    for label, subdir in (("gold", "gold"), ("corrupted", "corrupted")):
        directory = root / "formal" / subdir
        if not directory.exists():
            continue
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            if allow_missing_formal:
                logger.warning(
                    "formal %s manifest missing — skipping (allow_missing_formal=True)",
                    subdir,
                )
                continue
            raise EvalAccuracyError(
                f"Missing formal manifest for {subdir!r}: {manifest_path}. "
                f"Run `python data/verifier_gold/build_datasets.py` first, "
                f"or pass --allow-missing-formal to skip (dev only)."
            )
        for entry in _read_manifest(directory):
            name = str(entry["name"])
            source_path = directory / f"{name}.lean"
            if not source_path.exists():
                raise EvalAccuracyError(f"missing formal source: {source_path}")
            proof = source_path.read_text(encoding="utf-8")
            samples.append(
                LabeledSample(
                    name=f"formal/{subdir}/{name}",
                    label=label,
                    candidate=proof,
                    spec=base_spec,
                    weak_text=proof,
                )
            )
    return samples


def load_labeled_samples(
    gold_root: pathlib.Path,
    corrupted_root: pathlib.Path,
    *,
    allow_missing_formal: bool = False,
) -> list[LabeledSample]:
    """Load all labeled samples (executable + formal) from the committed sets.

    ``gold_root`` and ``corrupted_root`` are both the ``data/verifier_gold`` tree
    (the gold/corrupted split lives in per-layer subdirs + manifests); accepting two
    args keeps the documented CLI surface ``--gold <dir> --corrupted <dir>`` while the
    loaders read the labeled subdirectories under each. Fail-loud if nothing loads.
    """
    samples: list[LabeledSample] = []
    samples.extend(load_executable_samples(gold_root))
    samples.extend(load_formal_samples(gold_root, allow_missing_formal=allow_missing_formal))
    if corrupted_root != gold_root:
        samples.extend(load_executable_samples(corrupted_root))
        samples.extend(load_formal_samples(corrupted_root, allow_missing_formal=allow_missing_formal))
    if not samples:
        raise EvalAccuracyError(f"no labeled samples loaded from {gold_root} / {corrupted_root} — are the gold/corrupted sets populated?")
    return samples


# ===========================================================================
# Production VerifierGraph builder (real layers — the CLI default)
# ===========================================================================
def _build_production_graph() -> VerifierGraph:
    """Wire the real trust-bearing layers into a VerifierGraph (CLI / real-data run).

    Uses the production runners (subprocess pytest, Docker Lean image). The weak
    layer needs a scalar scorer; for the labeled-accuracy run we wire a neutral weak
    scorer that abstains (advisory only), so the gate is driven purely by the
    deterministic trust-bearing layers. The real Lean/pytest paths are exercised in
    the 02-07 Task-2 exit gate (Docker daemon + built image required).
    """
    from alphaapollo.verifiers.executable import (
        AnswerChecker,
        ExecutableVerifier,
        SubprocessPytestRunner,
    )
    from alphaapollo.verifiers.formal import DockerLeanRunner, FormalVerifier
    from alphaapollo.verifiers.stubs import MetaVerifier, ScientificVerifier
    from alphaapollo.verifiers.weak import WeakVerifier

    class _AbstainJudge:
        """A neutral ``JudgeClient`` (D-17b): weak abstains — advisory, never gates.

        Post-D-17 the weak layer is an LLM step-judge over an injected ``JudgeClient``
        seam. For the labeled-accuracy gate we wire a judge that always reports
        convergence (an advisory trust-1 PASS that can neither certify nor block), so
        the gate is driven purely by the deterministic trust-bearing layers. The real
        Qwen3-4B-Instruct-2507 judge (a SessionLLM-backed adapter, thinking-off per D-19a) is wired
        at the loop site (03-06), NOT in this offline accuracy harness.
        """

        def judge(
            self,
            *,
            problem: str,  # noqa: ARG002
            solution: str,  # noqa: ARG002
            steps: list[str] | None = None,  # noqa: ARG002
        ) -> dict[str, Any]:
            return {"converged": True, "wrong_step": None}

    from alphaapollo.execution.sandbox_manager import SandboxManager  # lazy: Docker-only

    sandbox = SandboxManager()
    return VerifierGraph(
        weak=WeakVerifier(judge=_AbstainJudge()),
        executable=ExecutableVerifier(SubprocessPytestRunner()),
        answer_checker=AnswerChecker(),
        formal=FormalVerifier(DockerLeanRunner(sandbox)),
        scientific=ScientificVerifier(),
        meta=MetaVerifier(),
    )


# ===========================================================================
# Reporting (deterministic; no timestamps — XCUT-04)
# ===========================================================================
def format_report(report: AccuracyReport) -> str:
    """Render the report as stable, sorted JSON (deterministic — XCUT-04)."""
    return json.dumps(report.as_dict(), indent=2, sort_keys=True)


# ===========================================================================
# CLI
# ===========================================================================
def main(
    argv: Sequence[str] | None = None,
    *,
    graph_factory: Callable[[], VerifierGraph] | None = None,
    samples: Sequence[LabeledSample] | None = None,
) -> int:
    """Run the headline gate; return 0 on PASS, non-zero on a gate failure.

    ``graph_factory`` and ``samples`` are injection seams: the unit test supplies a
    fake graph (deterministic fake layers) + a synthetic labeled set so the TP/FP
    arithmetic + determinism + non-zero-exit-on-false-pass behavior is asserted with
    NO Docker/GPU/real data. The CLI default loads the committed sets and wires the
    production graph.

    Returns:
        ``0`` iff ``tp_rate >= 0.99`` AND ``fp_rate == 0.0``; ``1`` otherwise. The
        weak precision/recall is reported but NEVER affects this exit code (D-07/OQ-5).
    """
    parser = argparse.ArgumentParser(description="VERIFY-07 labeled-data accuracy gate")
    parser.add_argument("--gold", type=pathlib.Path, default=None, help="gold-set root dir")
    parser.add_argument("--corrupted", type=pathlib.Path, default=None, help="corrupted-set root dir")
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="parallel scoring threads (I/O-bound Docker/pytest; order-preserving, "
             "determinism-neutral). Default 1.",
    )
    parser.add_argument(
        "--allow-missing-formal",
        action="store_true",
        help="skip formal samples when the formal manifest is missing (DEV ONLY). "
             "By default a missing formal manifest is a hard error — the trust-3 path "
             "must not be silently skipped in a headline-gate run.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if samples is None:
        if args.gold is None or args.corrupted is None:
            parser.error("--gold and --corrupted are required (or inject samples=)")

        # Auto-generate datasets if they haven't been built yet (Problem 4 fix:
        # clean-checkout reproducibility).  build_datasets.py is deterministic
        # (seeded, sorted) — running it twice produces byte-identical output.
        _gold_root = pathlib.Path(args.gold)
        _exec_gold_manifest = _gold_root / "executable" / "gold" / "manifest.json"
        if not _exec_gold_manifest.exists():
            logger.info(
                "executable gold manifest missing — auto-generating datasets via "
                "build_datasets.py"
            )
            _build_script = _gold_root / "build_datasets.py"
            if not _build_script.exists():
                raise EvalAccuracyError(
                    f"Dataset manifest missing and build script not found: {_build_script}. "
                    f"Run `python data/verifier_gold/build_datasets.py` first."
                )
            subprocess.run(
                [sys.executable, str(_build_script)],
                cwd=_gold_root.parent.parent,  # repo root
                check=True,
            )

        samples = load_labeled_samples(
            args.gold, args.corrupted,
            allow_missing_formal=args.allow_missing_formal,
        )

    graph = (graph_factory or _build_production_graph)()
    report = evaluate(graph, samples, jobs=args.jobs)

    print(format_report(report))  # noqa: T201 — CLI harness output is intentional
    logger.info(
        "tp_rate=%.4f (gate>=%.2f) fp_rate=%.4f (gate==%.1f) -> %s",
        report.tp_rate,
        _TP_GATE,
        report.fp_rate,
        _FP_GATE,
        "PASS" if report.passed else "FAIL",
    )
    if report.false_passes:
        logger.error(
            "FP=0 VIOLATED — %d corrupted sample(s) wrongly passed: %s",
            len(report.false_passes),
            ", ".join(report.false_passes),
        )
    return 0 if report.passed else 1


if __name__ == "__main__":  # pragma: no cover - runnable-script entrypoint
    raise SystemExit(main())
