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

"""AlphaApollo learning line — the verl-extension training layer.

Three sibling training paths, split by how the "update" step works:

- ``on_policy``  — sample -> evaluate -> update via verl gradient step (GRPO, CoDaPO, ...)
- ``off_policy`` — static data -> forward -> loss -> update via verl engine (SFT, DPO, ...)
- ``text_opt``   — sample -> evaluate -> text mutation, no verl / no gradient
                   (TextGrad, GEPA, SkillOpt) [skeleton]

External components (rollout, reward manager, environments, datasets, schema) are
NOT owned here — the learning line only *imports* the existing files owned by other
lines (e.g. ``core.generation.multi_turn_rollout.rollout_loop`` for sampling,
``core.reward_manager.episode`` for reward). Test/QA and model export live under
``export`` (reserved).
"""
