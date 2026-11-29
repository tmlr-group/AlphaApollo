# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Runtime-neutral Agentic robotics evaluation method adapters.

This module is the supported import surface; the implementations live in the
sibling private package ``_agentic``, one lifecycle or boundary per module:
``grants`` (the tool vocabulary), ``vla_provider`` (inference with timeout and
quarantine), ``finish_environment`` (the typed STOP boundary), ``outcome`` (the
run outcome contract), ``session`` (episode tools, memory, and evidence), ``workflow_session``
(sequential stages sharing one episode), and ``runner`` (Agent trajectory execution adapters).
"""

from alphaapollo.domains.robotics.planning.methods._agentic.grants import (
    EVALUATION_TOOL_IDS,
    PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    CONTEXT_EXHAUSTED_AFTER_COMPACTION,
    AgenticRunFailure,
    AgenticRunOutcome,
    context_exhaustion_stop,
)
from alphaapollo.domains.robotics.planning.methods._agentic.runner import (
    AgentEpisodeRunner,
    AgenticEvaluationMethod,
    EpisodeMemory,
    RuntimeAgentEpisodeRunner,
)
from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisodeSession
from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import AgenticVLAProvider
from alphaapollo.domains.robotics.planning.methods._agentic.workflow_session import (
    WorkflowEpisodeSession,
)

__all__ = [
    "CONTEXT_EXHAUSTED_AFTER_COMPACTION",
    "EVALUATION_TOOL_IDS",
    "PERCEPTION_TOOL_IDS",
    "AgentEpisodeRunner",
    "AgentEpisodeSession",
    "AgenticEvaluationMethod",
    "AgenticRunFailure",
    "AgenticRunOutcome",
    "AgenticVLAProvider",
    "EpisodeMemory",
    "RuntimeAgentEpisodeRunner",
    "WorkflowEpisodeSession",
    "context_exhaustion_stop",
    "validate_evaluation_tool_ids",
]
