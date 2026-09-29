"""Compatibility tests for the split Agentic method implementation."""

from alphaapollo.reasoning.robotics.methods._agentic.grants import (
    EVALUATION_TOOL_IDS as SplitToolIds,
)
from alphaapollo.reasoning.robotics.methods._agentic.grants import (
    validate_evaluation_tool_ids as split_validate,
)
from alphaapollo.reasoning.robotics.methods._agentic.outcome import (
    AgenticRunFailure as SplitFailure,
)
from alphaapollo.reasoning.robotics.methods._agentic.outcome import (
    AgenticRunOutcome as SplitOutcome,
)
from alphaapollo.reasoning.robotics.methods._agentic.runner import (
    AgenticEvaluationMethod as SplitMethod,
)
from alphaapollo.reasoning.robotics.methods._agentic.runner import (
    RuntimeAgentEpisodeRunner as SplitRunner,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import (
    AgenticVLAProvider as SplitProvider,
)
from alphaapollo.reasoning.robotics.methods._agentic.workflow_runner import (
    WorkflowAgentEpisodeRunner as SplitWorkflowRunner,
)
from alphaapollo.reasoning.robotics.methods._agentic.workflow_session import (
    WorkflowEpisodeSession as SplitWorkflowSession,
)
from alphaapollo.reasoning.robotics.methods.agentic import (
    EVALUATION_TOOL_IDS,
    AgenticEvaluationMethod,
    AgenticRunFailure,
    AgenticRunOutcome,
    AgenticVLAProvider,
    RuntimeAgentEpisodeRunner,
    WorkflowAgentEpisodeRunner,
    WorkflowEpisodeSession,
    validate_evaluation_tool_ids,
)


def test_agentic_facade_reexports_split_implementations() -> None:
    assert EVALUATION_TOOL_IDS is SplitToolIds
    assert validate_evaluation_tool_ids is split_validate
    assert AgenticRunFailure is SplitFailure
    assert AgenticRunOutcome is SplitOutcome
    assert AgenticEvaluationMethod is SplitMethod
    assert RuntimeAgentEpisodeRunner is SplitRunner
    assert WorkflowAgentEpisodeRunner is SplitWorkflowRunner
    assert WorkflowEpisodeSession is SplitWorkflowSession
    assert AgenticVLAProvider is SplitProvider
