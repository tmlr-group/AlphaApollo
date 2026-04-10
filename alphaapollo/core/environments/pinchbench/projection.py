"""Action projection for PinchBench RL training.

Reuses the CLI sandbox projection — all CLI benchmarks share <bash_command> action format.
"""
from alphaapollo.core.environments.cli_sandbox.projection import cli_sandbox_projection

pinchbench_projection = cli_sandbox_projection
