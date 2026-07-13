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

"""Off-policy loss plugins (placeholder).

SFT is a pure passthrough and needs no custom loss. Future two-forward losses (e.g.
DPO) land here as ``<algo>.py``, registered via ``register_distillation_loss`` — with
reference log-probs precomputed at preprocessing time to avoid threading a second
frozen model through verl's single-model engine.
"""
