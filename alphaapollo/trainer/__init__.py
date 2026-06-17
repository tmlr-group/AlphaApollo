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

"""AlphaApollo trainer extension layer (pure-Python foundation).

AlphaApolloRayPPOTrainer is re-exported by trainer.py in Plan 02; this barrel
intentionally does NOT forward-import it so wave-1 modules import cleanly.
"""

from alphaapollo.trainer import algos, metrics
from alphaapollo.trainer.algos import apply_invalid_action_penalty
from alphaapollo.trainer.metrics import compute_episode_metrics
from alphaapollo.trainer.trainer import AlphaApolloRayPPOTrainer
