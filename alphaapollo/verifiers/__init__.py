"""alphaapollo.verifiers — the layered VerifierGraph "truth oracle" package.

Public surface barrel (mirrors ``alphaapollo/schema/__init__.py``). This Wave-1
plan (02-01) ships the interface-first contracts from ``base.py``; later plans
add the concrete layers and the graph:

  - 02-04 / 03-08 (D-17): ``WeakVerifier`` (a Qwen3-4B-Instruct-2507 LLM step-judge over an
    injected ``JudgeClient`` seam, trust 1 advisory), ``ExecutableVerifier``
    (pytest, trust 2) + ``AnswerChecker`` (now a GT-free AIME format/extraction
    check at a low format-valid trust — D-17a).
  - 02-05: ``FormalVerifier`` (Lean, trust 3) + SMT stub, scientific/meta
    pass-through stubs, ``false_positive_risk`` floors, witness storage.
  - 02-06: ``VerifierGraph`` (cheap -> expensive composition, trust aggregation).

Import direction: this package imports FROM ``alphaapollo.schema`` (the frozen
bus) only. NO verl import (XCUT-02) — the only verl-touching collaborator
(``reward_model/scalar_rm.py``) is consumed solely through its ``score()`` text
interface, behind the ``Scorer`` seam.
"""

from __future__ import annotations

from alphaapollo.verifiers.base import (
    JudgeClient,
    LeanRunner,
    PytestRunner,
    Scorer,
    Verifier,
)
from alphaapollo.verifiers.executable import (
    AnswerChecker,
    ExecutableVerifier,
    SubprocessPytestRunner,
    is_aime_answer_problem,
)
from alphaapollo.verifiers.formal import (
    DockerLeanRunner,
    FormalVerifier,
    is_formal_problem,
)
from alphaapollo.verifiers.fp_risk import WitnessWriter, false_positive_risk
from alphaapollo.verifiers.graph import (
    VerifierGraph,
    VerifierGraphError,
    VerifierGraphReport,
)
from alphaapollo.verifiers.stubs import MetaVerifier, ScientificVerifier
from alphaapollo.verifiers.weak import WeakVerifier

__all__ = [
    "Verifier",
    "Scorer",
    "JudgeClient",
    "LeanRunner",
    "PytestRunner",
    "WeakVerifier",
    "ExecutableVerifier",
    "AnswerChecker",
    "SubprocessPytestRunner",
    "is_aime_answer_problem",
    "FormalVerifier",
    "DockerLeanRunner",
    "is_formal_problem",
    "ScientificVerifier",
    "MetaVerifier",
    "false_positive_risk",
    "WitnessWriter",
    "VerifierGraph",
    "VerifierGraphReport",
    "VerifierGraphError",
]
