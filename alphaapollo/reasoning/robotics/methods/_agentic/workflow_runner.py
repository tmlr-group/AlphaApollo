# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Compatibility adapter for callers that still supply a Workflow Runtime."""

from alphaapollo.reasoning.robotics.methods._agentic.runner import RuntimeAgentEpisodeRunner
from alphaapollo.reasoning.robotics.methods._agentic.workflow_session import WorkflowEpisodeSession


class WorkflowAgentEpisodeRunner(RuntimeAgentEpisodeRunner, WorkflowEpisodeSession):
    """Apply the Runtime adapter to the shared Workflow episode session."""
