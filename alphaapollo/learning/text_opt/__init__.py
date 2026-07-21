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

"""Text-based optimization: sample -> evaluate -> text mutation (no verl, no gradient).

Optimizes prompt / skill / harness text rather than model parameters. On the
shared ``branch/learning/file_example`` roadmap base, Stage 1 reuses the legacy
Reasoning model and AIME evaluation seams while the TextGrad adapter lives under
``optimizers``.

This source branch is not a direct ``refactor/architecture-vnext`` PR: the clean
migration must inject ``alphaapollo.common.generation.GenerationBackend`` and an
owner-provided fitness policy rather than restoring the deleted legacy modules.
GEPA / SkillOpt and verified fitness remain explicitly deferred.
"""
