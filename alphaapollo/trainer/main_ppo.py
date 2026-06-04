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

"""Import-safe stub for AlphaApollo PPO training entry point (D-10).

Phase 4 (CONFIG-04) expands main_entry with:
    import ray, hydra
    from verl.trainer.main_ppo import run_ppo
    from alphaapollo.trainer.task_runner import AlphaApolloTaskRunner

    @hydra.main(config_path="configs", config_name="ppo_trainer_smoke", version_base=None)
    def main(config):
        runner_cls = ray.remote(num_cpus=1)(AlphaApolloTaskRunner)
        run_ppo(config, task_runner_class=runner_cls)
"""

from __future__ import annotations


def main_entry(config):
    """Hydra entry point for AlphaApollo PPO training.

    Phase 4 (CONFIG-04) fills: ray.remote(AlphaApolloTaskRunner) + run_ppo(task_runner_class=...).
    """
    raise NotImplementedError(
        "Phase 4 (CONFIG-04): implement Hydra @main + run_ppo(task_runner_class=AlphaApolloTaskRunner)."
    )
