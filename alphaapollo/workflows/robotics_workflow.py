# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Compatibility imports for the Robotics Workflow episode adapter.

Implementation and repository consumers live in ``_robotics.workflow``.
"""

from alphaapollo.workflows._robotics.workflow import (
    RoboticsWorkflowRuntime as RoboticsWorkflowRuntime,
)

__all__ = ["RoboticsWorkflowRuntime"]
