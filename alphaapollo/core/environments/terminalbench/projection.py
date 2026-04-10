"""Action projection for TerminalBench RL training.

Reuses the CLI sandbox projection since all CLI benchmarks use the same
<bash_command>...</bash_command> action format.
"""
from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection

# Alias for consistency with make_envs dispatch pattern
terminalbench_projection = cli_sandbox_projection
