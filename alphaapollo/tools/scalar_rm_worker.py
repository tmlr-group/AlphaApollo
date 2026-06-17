"""
Compatibility shim. The canonical scalar reward model now lives at
`alphaapollo/reward_model/scalar_rm.py` in the AlphaApollo extension namespace.
This module re-exports it under the legacy name so existing imports
(`from alphaapollo.tools.scalar_rm_worker import ScalarRMWorker`) keep working.
"""

from alphaapollo.reward_model.scalar_rm import (
    DEFAULT_RM_MODEL,
    ScalarRewardModel as ScalarRMWorker,
    build_rm_input,
)

__all__ = ["ScalarRMWorker", "build_rm_input", "DEFAULT_RM_MODEL"]
