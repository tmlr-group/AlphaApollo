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

"""Trainer factory: select the trainer class by ``algorithm.adv_estimator``.

The base ``AlphaApolloRayPPOTrainer`` runs verl-native GRPO (and any estimator that
needs no fit()-loop hooks). Algorithms that need loop hooks ship a trainer subclass in
``algorithms/<algo>/`` and register here. Adding a new algorithm = new subclass + one
line below; the fit() loop and task_runner never change.

The subclass import is lazy (inside the branch) so importing the estimator's package —
and firing its ``@register_adv_est`` registration side-effect — only happens when that
estimator is actually selected.
"""

from __future__ import annotations

from alphaapollo.learning.on_policy.trainer import AlphaApolloRayPPOTrainer


def trainer_class_for(adv_estimator) -> type[AlphaApolloRayPPOTrainer]:
    """Return the trainer class for the given advantage estimator."""
    name = str(adv_estimator)
    if name == "codapo":
        from alphaapollo.learning.on_policy.algorithms.codapo import CoDaPOTrainer
        return CoDaPOTrainer
    return AlphaApolloRayPPOTrainer
