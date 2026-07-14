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

"""Reward-signal shaping applied inside the on-policy update.

These are NOT training algorithms (no advantage estimator / policy loss, no verl
registry seam) — they are adjustments to the reward/score tensors that the fit loop
applies before advantage computation:

- ``penalty``  — invalid-action penalty on token_level_scores

Future shaping ops (e.g. length normalization for the ``normalize_by_length`` flag)
land here too. Algorithms live in ``../algorithms``.

Named ``reward_shaping`` (not ``reward_manager``) on purpose: the reward *manager*
that computes ``rm_scores`` is the external, verl-registered
``alphaapollo.core.reward_manager.EpisodeRewardManager`` — this folder only *shapes*
that signal, and must not be confused with it.
"""

from alphaapollo.learning.on_policy.reward_shaping.penalty import apply_invalid_action_penalty
