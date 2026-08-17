"""The external proposer, driven through the repository's runtime.

These run without any agent CLI: the `fake` agent answers from a script, and the
Claude session exposes `argv` precisely so a test can assert the isolation
instead of trusting it.
"""

from __future__ import annotations

import json

import pytest

from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external import ClaudeCodeSession
from alphaapollo.workflows.bio.loop import SYSTEM, TOOL_FREE_SESSIONS, external_proposer

PROPOSAL = {"gene": "TP53", "reason": "a guess", "stop": False}


def test_a_scripted_agent_round_trips_a_proposal():
    propose = external_proposer(agent="fake", session={"answer": json.dumps(PROPOSAL)})

    assert propose("some context") == PROPOSAL


def test_prose_around_the_json_is_tolerated():
    """Models wrap the object in a fence or a sentence; the loop should not care."""
    answer = f"Sure, here you go:\n```json\n{json.dumps(PROPOSAL)}\n```\nHope that helps."
    propose = external_proposer(agent="fake", session={"answer": answer})

    assert propose("some context") == PROPOSAL


def test_an_unparseable_reply_becomes_a_rejected_round_not_a_crash():
    """Proposal legality is one of the measurements; crashing would discard it."""
    propose = external_proposer(agent="fake", session={"answer": "no JSON here at all"})
    proposal = propose("some context")

    assert "gene" not in proposal
    assert "unparseable reply" in proposal["reason"]
    assert proposal["raw"] == "no JSON here at all"


def test_codex_is_refused_because_its_tools_cannot_be_denied():
    """The answer is in the .h5ad on disk, so a tool-capable agent voids the task."""
    with pytest.raises(ValueError, match="no verified tool-free options"):
        external_proposer(agent="codex")

    assert "codex" not in TOOL_FREE_SESSIONS


def test_codex_via_pi_is_tool_free():
    assert TOOL_FREE_SESSIONS["codex_via_pi"]["tool_mode"] == "none"


def test_the_claude_command_line_grants_no_tools_and_replaces_the_system_prompt():
    """Asserted on the argv the session would run, not on our intent to deny them."""
    session = ClaudeCodeSession(**{**TOOL_FREE_SESSIONS["claude_code"], "model": "sonnet"})
    argv = session.argv(AgentTask(task_id="t", system=SYSTEM, prompt="context", tools=()))

    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--system-prompt") + 1] == SYSTEM
    assert "--safe-mode" in argv


def test_each_round_is_its_own_task_identity():
    propose = external_proposer(agent="fake", session={"answer": json.dumps(PROPOSAL)})

    assert propose("one") == propose("two") == PROPOSAL
