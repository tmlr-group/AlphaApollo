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
(sequential stages sharing one episode), and ``runner`` / ``workflow_runner``
(compatibility execution adapters).
"""

from alphaapollo.reasoning.robotics.methods._agentic.grants import (
    EVALUATION_TOOL_IDS,
    PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.reasoning.robotics.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
)
from alphaapollo.reasoning.robotics.methods._agentic.runner import (
    AgentEpisodeRunner,
    AgenticEvaluationMethod,
    EpisodeMemory,
    RuntimeAgentEpisodeRunner,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import AgenticVLAProvider
from alphaapollo.reasoning.robotics.methods._agentic.workflow_runner import (
    WorkflowAgentEpisodeRunner,
)
from alphaapollo.reasoning.robotics.methods._agentic.workflow_session import WorkflowEpisodeSession

__all__ = [
    "EVALUATION_TOOL_IDS",
    "PERCEPTION_TOOL_IDS",
    "AgentEpisodeRunner",
    "AgenticEvaluationMethod",
    "AgenticRunFailure",
    "AgenticRunOutcome",
    "AgenticVLAProvider",
    "EpisodeMemory",
    "RuntimeAgentEpisodeRunner",
    "WorkflowAgentEpisodeRunner",
    "WorkflowEpisodeSession",
    "validate_evaluation_tool_ids",
]
