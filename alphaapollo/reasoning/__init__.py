"""alphaapollo.reasoning — the Phase-3 model seam + propose-evaluate-revise package.

Public surface barrel (mirrors ``alphaapollo/verifiers/__init__.py``). This Wave-1
plan (03-03) ships the model seam — the injectable ``SessionLLM`` client and the
static ``ModelRouter`` — that keeps every loop/replay test GPU/vLLM-free and is
the D-05 record/replay seam. Later plans extend this barrel:

  - 03-04: the ``Orchestrator`` (lifecycle ``emit()`` dispatcher).
  - 03-06: the ``ProposeEvaluateReviseLoop`` + the ``JudgeClient`` adapter
    (which reuses this exact ``SessionLLM`` seam, D-17e).

Import direction: this package imports stdlib + ``alphaapollo`` only. NO verl
import (XCUT-02); ``openai``/vLLM is lazy-imported inside ``OpenAISessionLLM``
(D-08) so importing this barrel never pulls a heavy GPU/inference dependency.

NOTE for 03-04/03-06: keep ``__all__`` easy to append — add new names, do not
import not-yet-existing modules here.
"""

from __future__ import annotations

from alphaapollo.reasoning.loop import (
    AimeBoxedStrategy,
    AnswerExtractStrategy,
    LoopError,
    LoopResult,
    ProposeEvaluateReviseLoop,
    RoundRecord,
    SessionLLMJudgeAdapter,
    replay_session,
)
from alphaapollo.reasoning.model_router import ModelRouter, ModelRouterError
from alphaapollo.reasoning.orchestrator import (
    STEP_EVENT_ORDER,
    Orchestrator,
    OrchestratorError,
)
from alphaapollo.reasoning.session_llm import (
    OpenAISessionLLM,
    RecordedSessionLLM,
    SessionLLM,
    SessionLLMError,
)

__all__ = [
    # model seam (SessionLLM)
    "SessionLLM",
    "OpenAISessionLLM",
    "RecordedSessionLLM",
    "SessionLLMError",
    # routing seam (ModelRouter)
    "ModelRouter",
    "ModelRouterError",
    # lifecycle dispatcher (Orchestrator)
    "Orchestrator",
    "OrchestratorError",
    "STEP_EVENT_ORDER",
    # propose-evaluate-revise loop (ProposeEvaluateReviseLoop)
    "ProposeEvaluateReviseLoop",
    "replay_session",
    "LoopError",
    "LoopResult",
    "RoundRecord",
    "AnswerExtractStrategy",
    "AimeBoxedStrategy",
    "SessionLLMJudgeAdapter",
]
