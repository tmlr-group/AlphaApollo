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

"""AlphaApollo TaskRunner: subclasses verl TaskRunner, injects envs/traj_collector (CONFIG-02, D-07).

Inherits verl 0.9 TaskRunner and reuses its worker registration (add_actor_rollout_worker /
add_critic_worker / add_ref_policy_worker / init_resource_pool_mgr). Only run() is overridden to
swap the trainer construction for AlphaApolloRayPPOTrainer and inject envs/traj_collector.

Design rules (D-07):
  - Adaptation 1: AlphaApolloTrainer -> AlphaApolloRayPPOTrainer (Phase-2 D-08 canonical name)
  - Adaptation 2: reuse parent fragments (add_*/init_resource_pool_mgr) - do NOT wholesale-copy verl run()
  - N: RL main chain is pure episode rule reward, no model RM -> do NOT register RewardModel role;
       do NOT pass reward_fn (built inside trainer __init__)
  - W: verl rollout.n MUST be 1; GRPO grouping is in env.rollout.n
"""

from __future__ import annotations

import ray
from verl.trainer.main_ppo import TaskRunner, create_rl_dataset, create_rl_sampler


class AlphaApolloTaskRunner(TaskRunner):
    def run(self, config):
        from omegaconf import OmegaConf
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.fs import copy_to_local
        from verl.utils.dataset.rl_dataset import collate_fn

        OmegaConf.resolve(config)

        # [MINE] CODA-02: registers @register_adv_est("codapo") as an import side-effect.
        # Must run BEFORE AlphaApolloRayPPOTrainer is instantiated/fit() resolves
        # adv_estimator, so the "codapo" registry entry exists when needed.
        import alphaapollo.trainer.codapo  # noqa: F401 — registration side-effect

        # --- Reuse parent worker registration (actor/critic/ref — do not copy verl run() body) ---
        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        # N: pure rule reward — do NOT register RewardModel role
        self.add_ref_policy_worker(config, actor_rollout_cls)
        resource_pool_manager = self.init_resource_pool_mgr(config)

        # --- tokenizer / processor ---
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust)
        processor = hf_processor(local_path, trust_remote_code=trust, use_fast=True)

        # --- AlphaApollo injection: envs + traj_collector ---
        from alphaapollo.core.environments import make_envs
        from alphaapollo.core.generation.multi_turn_rollout import TrajectoryCollector
        from alphaapollo.trainer.trainer import AlphaApolloRayPPOTrainer  # D-07 adaptation 1

        envs, val_envs = make_envs(config)
        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        # GRPO grouping is via env.rollout.n; verl rollout.n MUST be 1 (W/round-11)
        assert config.actor_rollout_ref.rollout.n == 1, \
            "GRPO 通过 env.rollout.n 实现，verl rollout.n 必须为 1"

        # --- datasets ---
        train_dataset = create_rl_dataset(
            config.data.train_files, config.data, tokenizer, processor, is_train=True
        )
        val_dataset = create_rl_dataset(
            config.data.val_files, config.data, tokenizer, processor, is_train=False
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # --- build AlphaApolloRayPPOTrainer (D-07: use subclass, not parent trainer directly) ---
        # N: do NOT pass reward_fn — EpisodeRewardManager is constructed inside trainer __init__ (D-07)
        trainer = AlphaApolloRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            # AlphaApollo multi-turn injection
            traj_collector=traj_collector,
            envs=envs,
            val_envs=val_envs,
        )
        # W: super().init_workers() internally wires LLMServerManager -> HYBRID.
        #    AlphaApolloRayPPOTrainer.init_workers() then injects llm_client into traj_collector.
        trainer.init_workers()
        trainer.fit()
