# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""VLABench integration; importing the backend does not import its simulator."""

from alphaapollo.common.execution.robotics.backends.vlabench.adapter import VLABenchBackend
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import validate_vlabench_task

__all__ = ["VLABenchBackend", "validate_vlabench_task"]
