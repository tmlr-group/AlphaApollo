"""ReasoningWorkflow: the pluggable orchestration seam.

A propose->verify->revise **loop** is one workflow form, not the only one. Other
forms -- best-of-N selection, multi-branch fork/prune, a judge-panel over several
attempts -- are future implementations of this same interface. They are deferred
this phase (Branch = 1, budget not scheduled); adding one later is a new class that
implements ``run``, with no change to the loop core, the Solver/Verifier protocols,
or the frozen schema.

``SingleBranchLoop`` is the first and, this phase, only implementation. It satisfies
this Protocol structurally -- it does not import or subclass ``ReasoningWorkflow`` --
so the interface stays a description of the seam, not a base class the loop depends on.

Design note. The stable part of the contract is ``run(problem) -> LoopResult``: a
workflow consumes a ``ProblemSpec`` and returns the candidates, reports, and (on a
certified solve) the ``SolutionPackage``. ``session_id`` and ``branch_id`` are
orchestration identifiers threaded through for trajectory attribution; a multi-branch
workflow allocates its own ``branch_id`` per branch while reusing the same seam.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from alphaapollo.reasoning.loop import LoopResult
from alphaapollo.schema import ProblemSpec

__all__ = ["ReasoningWorkflow"]


@runtime_checkable
class ReasoningWorkflow(Protocol):
    """Run a problem through some orchestration and return a ``LoopResult``.

    Implementations own the *policy* (how many candidates, whether to branch, when
    to stop); they compose an injected Solver, Verifier, and TrajectoryStore and must
    preserve the invariants the loop already guarantees -- GT isolation, untrusted
    deep-copy isolation, and the FP=0 certification gate.
    """

    def run(
        self,
        problem: ProblemSpec,
        *,
        session_id: str,
        branch_id: str = "main",
    ) -> LoopResult: ...
