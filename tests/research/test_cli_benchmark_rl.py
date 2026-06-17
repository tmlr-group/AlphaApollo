"""Tests for CLI benchmark RL training environments.

Verifies module structure, imports, and projection functions.
Does NOT test actual sandbox execution (requires Docker/external deps).
"""
import pytest


class TestModuleImports:
    """Verify all CLI benchmark RL modules import correctly."""

    def test_cli_sandbox_module_imports(self):
        from alphaapollo.core.environments.cli_sandbox import build_cli_sandbox_envs, cli_sandbox_projection
        assert callable(build_cli_sandbox_envs)
        assert callable(cli_sandbox_projection)

    def test_terminalbench_module_imports(self):
        from alphaapollo.core.environments.terminalbench import build_terminalbench_envs, terminalbench_projection
        assert callable(build_terminalbench_envs)
        assert callable(terminalbench_projection)

    def test_pinchbench_module_imports(self):
        from alphaapollo.core.environments.pinchbench import build_pinchbench_envs, pinchbench_projection
        assert callable(build_pinchbench_envs)
        assert callable(pinchbench_projection)

    def test_environment_managers_importable(self):
        from alphaapollo.core.environments.env_manager import (
            CLISandboxEnvironmentManager,
            TerminalBenchEnvironmentManager,
            PinchBenchEnvironmentManager,
        )
        assert CLISandboxEnvironmentManager is not None
        assert TerminalBenchEnvironmentManager is not None
        assert PinchBenchEnvironmentManager is not None

    def test_prompt_templates_importable(self):
        from alphaapollo.core.environments.prompts.cli_benchmark import (
            get_cli_benchmark_policy_prompt,
            get_cli_benchmark_observation_template,
        )
        assert callable(get_cli_benchmark_policy_prompt)
        assert callable(get_cli_benchmark_observation_template)


class TestCLISandboxProjection:
    """Test cli_sandbox_projection function."""

    def test_bash_command_extraction(self):
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        results, valids = cli_sandbox_projection(["<bash_command>ls -la</bash_command>"])
        assert results == ["<bash_command>ls -la</bash_command>"]
        assert valids == [1]

    def test_answer_extraction(self):
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        results, valids = cli_sandbox_projection(["<answer>done</answer>"])
        assert results == ["<answer>done</answer>"]
        assert valids == [1]

    def test_answer_priority_over_bash(self):
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        results, valids = cli_sandbox_projection(["<bash_command>ls</bash_command><answer>done</answer>"])
        assert "<answer>" in results[0]
        assert valids == [0]  # Both tags present -> invalid

    def test_empty_action(self):
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        results, valids = cli_sandbox_projection(["just some text without tags"])
        assert results == [""]
        assert valids == [0]

    def test_multiple_actions(self):
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        actions = [
            "<bash_command>cd /workspace</bash_command>",
            "<answer>done</answer>",
            "no tags here",
        ]
        results, valids = cli_sandbox_projection(actions)
        assert len(results) == 3
        assert valids == [1, 1, 0]


class TestPromptTemplates:
    """Test CLI benchmark prompt templates."""

    def test_no_history_prompt(self):
        from alphaapollo.core.environments.prompts.cli_benchmark import get_cli_benchmark_policy_prompt
        prompt = get_cli_benchmark_policy_prompt(use_history=False, max_steps=4)
        assert "{question}" in prompt
        assert "bash_command" in prompt
        assert "{memory_context}" not in prompt

    def test_history_prompt(self):
        from alphaapollo.core.environments.prompts.cli_benchmark import get_cli_benchmark_policy_prompt
        prompt = get_cli_benchmark_policy_prompt(use_history=True, max_steps=4)
        assert "{question}" in prompt
        assert "{memory_context}" in prompt
        assert "{step_count}" in prompt

    def test_observation_template(self):
        from alphaapollo.core.environments.prompts.cli_benchmark import get_cli_benchmark_observation_template
        template = get_cli_benchmark_observation_template()
        assert "{stdout}" in template
        assert "{stderr}" in template
        assert "{exit_code}" in template


class TestTerminalBenchProjectionAlias:
    """Verify terminalbench and pinchbench projections reuse cli_sandbox."""

    def test_terminalbench_is_alias(self):
        from alphaapollo.core.environments.terminalbench.projection import terminalbench_projection
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        assert terminalbench_projection is cli_sandbox_projection

    def test_pinchbench_is_alias(self):
        from alphaapollo.core.environments.pinchbench.projection import pinchbench_projection
        from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection
        assert pinchbench_projection is cli_sandbox_projection
