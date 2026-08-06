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

"""Off-policy training: static data -> forward -> loss -> update (verl engine).

No sampling loop. Entry: ``main_off_policy`` (hydra) -> verl-native
``verl.trainer.sft_trainer.run_sft`` as a pure passthrough (no trainer subclass).
Preference-optimization algorithms (DPO / SimPO / KTO) live one-file-each under
``algorithms``. Their distinguishing feature is the loss, attached through a custom
loss function and a thin ``SFTTrainer`` subclass. The verl-native baseline (SFT) has
no algorithm file, mirroring GRPO on the on-policy side.
"""
