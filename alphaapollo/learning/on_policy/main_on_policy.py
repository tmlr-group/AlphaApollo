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

"""AlphaApollo PPO training entry point.

Hydra @main entry that invokes verl's run_ppo with an injected AlphaApolloTaskRunner.
Heavy imports (ray, run_ppo, AlphaApolloTaskRunner) live INSIDE main_entry() to keep
the module import-safe for --cfg job introspection and unit tests.

Usage:
    python -m alphaapollo.learning.on_policy.main_on_policy                        # normal launch
    python -m alphaapollo.learning.on_policy.main_on_policy --cfg job              # GPU-free config resolve gate
    AA_MODEL_PATH=x AA_TRAIN_FILES=/tmp/x.parquet AA_VAL_FILES=/tmp/y.parquet \\
        python -m alphaapollo.learning.on_policy.main_on_policy --cfg job          # with placeholders
"""

from __future__ import annotations

import hydra


def main_entry(config):
    """Hydra entry point for AlphaApollo PPO training.

    Wires run_ppo(config, task_runner_class=ray.remote(AlphaApolloTaskRunner)).
    All heavy imports are inside this function so the module stays import-safe.

    Args:
        config: Hydra OmegaConf config loaded from alphaapollo/learning/on_policy/configs/ppo_trainer_informal_math.yaml.
    """
    import ray
    from verl.trainer.main_ppo import run_ppo
    from alphaapollo.learning.on_policy.task_runner import AlphaApolloTaskRunner
    from verl.utils.device import auto_set_device
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    # Mirrors verl's parent main(): device migration + reward-config migration must
    # run before run_ppo (see third_party/verl/verl/trainer/main_ppo.py:46-47).
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)

    runner_cls = ray.remote(num_cpus=1)(AlphaApolloTaskRunner)
    run_ppo(config, task_runner_class=runner_cls)


@hydra.main(config_path="configs", config_name="ppo_trainer_informal_math", version_base=None)
def main(config):
    main_entry(config)


if __name__ == "__main__":
    main()
