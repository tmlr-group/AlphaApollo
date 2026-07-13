# Copyright 2026 TMLR Group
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

"""AlphaApollo SFT training entry point.

Thin hydra @main entry that calls verl-native run_sft — pure passthrough, no SFTTrainer
subclass.  All heavy imports (verl run_sft) live inside main_entry() to keep the module
import-safe for --cfg job introspection and unit tests.

The config is loaded from alphaapollo/learning/off_policy/configs/sft_trainer_informal_math.yaml which
inherits verl's sft_trainer_engine via hydra.searchpath overlay (mirrors ppo_trainer_informal_math).

Note: run_sft calls initialize_global_process_group() so real training must be launched
under torchrun (the SFT launcher YAMLs already set launcher: torchrun).

Usage:
    # GPU-free config resolve gate:
    python -m alphaapollo.learning.off_policy.main_off_policy --cfg job

    # Real SFT training launch (GPU required — via alphaapollo.workflows.sft):
    torchrun --standalone --nnodes=1 --nproc-per-node=2 \\
        -m alphaapollo.learning.off_policy.main_off_policy \\
        data.train_files=/path/to/train.parquet \\
        data.val_files=/path/to/val.parquet \\
        model.path=Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import hydra


def main_entry(config):
    """Hydra entry point for AlphaApollo SFT training.

    Pure passthrough: calls verl run_sft with the resolved config.
    All heavy imports are inside this function so the module stays import-safe.

    Args:
        config: Hydra OmegaConf config loaded from
            alphaapollo/learning/off_policy/configs/sft_trainer_informal_math.yaml.
    """
    try:
        from verl.trainer.sft_trainer import auto_set_device
        auto_set_device(config)
    except (ImportError, AttributeError):
        # auto_set_device is NPU autodetect — harmless to skip on CUDA
        pass

    from verl.trainer.sft_trainer import run_sft
    run_sft(config)


@hydra.main(config_path="configs", config_name="sft_trainer_informal_math", version_base=None)
def main(config):
    main_entry(config)


if __name__ == "__main__":
    main()
