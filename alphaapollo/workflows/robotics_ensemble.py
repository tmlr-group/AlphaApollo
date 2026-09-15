"""Compatibility imports for Robotics ensemble orchestration and reports.

Implementation and repository consumers live in ``_robotics.ensemble``.
"""

from alphaapollo.workflows._robotics.ensemble import (
    format_robotics_ensemble_report as format_robotics_ensemble_report,
)
from alphaapollo.workflows._robotics.ensemble import (
    run_robotics_ensemble as run_robotics_ensemble,
)

__all__ = ["format_robotics_ensemble_report", "run_robotics_ensemble"]
