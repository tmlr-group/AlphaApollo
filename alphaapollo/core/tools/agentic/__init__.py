"""Phase 4 agentic orchestration public package boundary."""
from __future__ import annotations

from .audit import create_audit_trail, finalize_audit_trail, record_audit_event
from .dispatch import dispatch_specialists
from .orchestrator import orchestrate_biology_question
from .planner import decompose_biology_question
from .models import (
    AgenticAnswer,
    AgenticAuditTrail,
    AgenticQueryPlan,
    AgenticRunResult,
    AgenticToolStep,
    AuditEvent,
    SpecialistResult,
)
from .specialists import (
    SpecialistCallable,
    default_specialist_registry,
    run_graph_specialist,
    run_kegg_specialist,
    run_literature_specialist,
    run_omics_specialist,
)
from .synthesis import synthesize_agentic_response

__all__ = [
    "AgenticAnswer",
    "AgenticAuditTrail",
    "AgenticQueryPlan",
    "AgenticRunResult",
    "AgenticToolStep",
    "AuditEvent",
    "SpecialistCallable",
    "SpecialistResult",
    "create_audit_trail",
    "decompose_biology_question",
    "dispatch_specialists",
    "default_specialist_registry",
    "finalize_audit_trail",
    "orchestrate_biology_question",
    "record_audit_event",
    "run_graph_specialist",
    "run_kegg_specialist",
    "run_literature_specialist",
    "run_omics_specialist",
    "synthesize_agentic_response",
]
