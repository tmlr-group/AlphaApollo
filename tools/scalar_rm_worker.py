"""
Compatibility shim. The canonical scalar reward model now lives at
`alphaapollo/core/generation/verl/workers/reward_model/scalar_rm.py` so it sits
under verl/workers/reward_model and inherits BasePPORewardModel, satisfying
the Q2 deployment requirement. This module re-exports it under the legacy
name so existing imports (`from tools.scalar_rm_worker import ScalarRMWorker`)
keep working.
"""

from alphaapollo.core.generation.verl.workers.reward_model.scalar_rm import (
    DEFAULT_RM_MODEL,
    ScalarRewardModel as ScalarRMWorker,
    build_rm_input,
)

__all__ = ["ScalarRMWorker", "build_rm_input", "DEFAULT_RM_MODEL"]
