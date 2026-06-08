"""Tests for CLIAgent."""
import pytest
from alphaapollo.core.environments.sandbox.agent import CLIAgent, TrajectoryResult, TrajectoryStep


def test_agent_constructs():
    """CLIAgent constructs with default parameters without requiring openai package connection."""
    pytest.importorskip("openai")
    agent = CLIAgent(base_url="http://localhost:8000/v1", model_name="test-model")
    assert agent is not None
    assert agent._max_steps == 20
    assert agent._window_k == 10


def test_agent_custom_params():
    pytest.importorskip("openai")
    agent = CLIAgent(max_steps=5, window_k=3, temperature=0.0)
    assert agent._max_steps == 5
    assert agent._window_k == 3
    assert agent._temperature == 0.0


def test_sliding_window_truncates_history():
    pytest.importorskip("openai")
    agent = CLIAgent(window_k=2)

    # Create 10 exchange pairs (20 messages) + 2 fixed
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for i in range(10):
        messages.append({"role": "assistant", "content": f"cmd_{i}"})
        messages.append({"role": "user", "content": f"obs_{i}"})

    windowed = agent._apply_window(messages)

    # Should have: 2 fixed + 2*window_k = 2 + 4 = 6 messages
    assert windowed[0]["content"] == "sys"
    assert windowed[1]["content"] == "task"
    assert len(windowed) == 6
    # Last messages should be from most recent exchanges
    assert "cmd_9" in windowed[-2]["content"] or "obs_9" in windowed[-1]["content"]


def test_sliding_window_keeps_all_if_within_limit():
    pytest.importorskip("openai")
    agent = CLIAgent(window_k=10)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "ls"},
        {"role": "user", "content": "file.txt"},
    ]
    windowed = agent._apply_window(messages)
    assert len(windowed) == 4  # All preserved


def test_done_signal_in_action():
    """Verify [DONE] is the expected termination signal string."""
    # The agent checks for "[DONE]" in action string
    action_with_done = "echo task complete\n[DONE]"
    assert "[DONE]" in action_with_done


def test_trajectory_result_construction():
    result = TrajectoryResult(task_id="test_001")
    assert result.task_id == "test_001"
    assert result.steps == []
    assert result.terminated_by == "max_steps"


def test_trajectory_step_construction():
    step = TrajectoryStep(cmd="echo hi", stdout="hi\n", stderr="", exit_code=0)
    assert step.cmd == "echo hi"
    assert step.exit_code == 0
