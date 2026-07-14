# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CoDaPO algorithm package.

One directory per algorithm (see ``../__init__.py``): ``core.py`` holds the pure
computation (advantage math, DuplicateBatchDataLoader, top-K selection, odd-step
reorganization) registered through verl's public seam
(``@register_adv_est("codapo")``); ``codapo_trainer.py`` holds the ``CoDaPOTrainer``
subclass that plugs that computation into the base trainer's fit() hooks.

Importing this package is the registration side-effect that ``task_runner`` relies
on (``import ...algorithms.codapo`` before ``fit()`` resolves the estimator) — the
``from .core import ...`` below runs the ``@register_adv_est`` decorator. The public
names are re-exported so existing ``from ...algorithms.codapo import X`` call sites
keep working unchanged after the module→package conversion.
"""

from alphaapollo.learning.on_policy.algorithms.codapo.core import (
    DuplicateBatchDataLoader,
    reorganize_batch_for_odd_step,
    compute_codapo_advantage_v3,
    top_k_codapo_questions,
    select_codapo_top_questions,
    validate_codapo_config,
    _compute_advantage_codapo,
)
from alphaapollo.learning.on_policy.algorithms.codapo.codapo_trainer import CoDaPOTrainer

__all__ = [
    "DuplicateBatchDataLoader",
    "reorganize_batch_for_odd_step",
    "compute_codapo_advantage_v3",
    "top_k_codapo_questions",
    "select_codapo_top_questions",
    "validate_codapo_config",
    "_compute_advantage_codapo",
    "CoDaPOTrainer",
]
