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

"""On-policy training: sample -> evaluate -> update (verl gradient step).

Entry: ``main_on_policy`` (hydra) -> ``task_runner.AlphaApolloTaskRunner`` ->
``trainer.AlphaApolloRayPPOTrainer`` (verl ``RayPPOTrainer`` subclass). The
advantage estimator is selected by ``algorithm.adv_estimator``; GRPO is verl-native,
CoDaPO lives in ``algorithms.codapo`` (registered via ``@register_adv_est``).
"""

from alphaapollo.learning.on_policy import metrics
from alphaapollo.learning.on_policy.reward_shaping import penalty
from alphaapollo.learning.on_policy.reward_shaping.penalty import apply_invalid_action_penalty
from alphaapollo.learning.on_policy.metrics import compute_episode_metrics
from alphaapollo.learning.on_policy.trainer import AlphaApolloRayPPOTrainer
