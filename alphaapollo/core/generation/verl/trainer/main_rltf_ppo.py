# Copyright 2026 TMLR Group
# Apache License 2.0
"""Entry point for the RLTF-FM (RL + Tool Feedback Modeling) pipeline.

Usage:
    python -m verl.trainer.main_rltf_ppo  [hydra overrides]

How FM injection works without touching ray_trainer / dp_actor / fsdp_workers:
  1. RLTFEpisodeRewardManager.__call__() builds FM tensors and stores them in
     batch.meta_info as a side-effect during reward computation (non-async path).
  2. RLTFActorRolloutRefWorker.init_model() calls super().init_model() (which
     creates a plain DataParallelPPOActor) then replaces self.actor with
     RLTFDataParallelPPOActor reusing the same FSDP module + optimizer.
  3. RLTFDataParallelPPOActor.update_policy() reads fm_tensors from meta_info
     and runs the FM backward after the RL micro-batch loop.

Config:
  reward_model.fm_weight      (float) — λ_FM; 0 disables FM entirely.
  reward_model.fm_max_seq_len (int)   — max token length for FM sequences (default 512).

Constraints:
  reward_model.launch_reward_fn_async must be False (default) — FM tensors are
  attached via side-effect and would be lost if the batch were serialised for a
  Ray remote call.
"""

import os

import hydra
import ray

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_rltf_ppo(config)


def run_rltf_ppo(config) -> None:
    if not ray.is_initialized():
        ray.init(
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true"}},
            num_cpus=config.ray_init.num_cpus,
        )
    runner = RLTFTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class RLTFTaskRunner:
    def run(self, config):
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # FM tensors are injected via reward manager side-effect — async reward
        # path serialises the batch, losing any meta_info modifications.
        if config.reward_model.get("launch_reward_fn_async", False):
            raise ValueError(
                "main_rltf_ppo requires reward_model.launch_reward_fn_async=False. "
                "FM tensors are attached to batch.meta_info during reward computation "
                "and would be lost if the batch were serialised for a Ray remote call."
            )

        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))

        from alphaapollo.core.environments import make_envs
        envs, val_envs = make_envs(config)

        oe_val_envs = None
        if config.data.get("oe_val_files", None):
            from omegaconf import OmegaConf, open_dict
            oe_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            with open_dict(oe_config):
                oe_config.env.max_steps = 1
                if hasattr(oe_config.env, "history_length"):
                    oe_config.env.history_length = 0
                oe_config.env.medical_training.enable_med_search = False
                oe_config.env.medical_training.enable_drug_kb = False
                oe_config.env.medical_training.enable_guideline_search = False
                if hasattr(oe_config.env, "seed"):
                    oe_config.env.seed = oe_config.env.seed + 2000
                # OE eval repeats each question 4 times (pass@4), so env needs 4× the slots
                oe_config.data.val_batch_size = config.data.val_batch_size * 4
            oe_val_envs = make_envs(oe_config)[1]

        from verl.utils import hf_processor, hf_tokenizer
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge
            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        # ---- Worker classes ----
        assert config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"], \
            "main_rltf_ppo only supports fsdp/fsdp2 actor strategy."
        assert config.critic.strategy in ["fsdp", "fsdp2"]

        from verl.single_controller.ray import RayWorkerGroup
        from verl.single_controller.base.decorator import Dispatch, register
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

        from verl.single_controller.ray.base import MAGIC_ATTR as _MAGIC_ATTR

        def _carry_magic_attr(child_method, parent_cls, method_name):
            """Copy MAGIC_ATTR from parent to child override so verl's dispatcher sees it."""
            parent_method = getattr(parent_cls, method_name, None)
            if parent_method and hasattr(parent_method, _MAGIC_ATTR):
                setattr(child_method, _MAGIC_ATTR, getattr(parent_method, _MAGIC_ATTR))
            return child_method

        class RLTFActorRolloutRefWorker(ActorRolloutRefWorker):
            """Calls super().init_model() then swaps the actor for an RLTF-FM variant.

            super().init_model() creates self.actor as DataParallelPPOActor.
            We immediately replace it with RLTFDataParallelPPOActor, reusing the
            already-initialised FSDP module and optimizer — no double initialisation.
            """
            @register(dispatch_mode=Dispatch.ONE_TO_ALL)
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from alphaapollo.core.generation.verl.workers.actor.rltf_dp_actor import RLTFDataParallelPPOActor
                    self.actor = RLTFDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )
        _carry_magic_attr(RLTFActorRolloutRefWorker.init_model, ActorRolloutRefWorker, "init_model")

        class RLTFAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
            @register(dispatch_mode=Dispatch.ONE_TO_ALL)
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from alphaapollo.core.generation.verl.workers.actor.rltf_dp_actor import RLTFDataParallelPPOActor
                    self.actor = RLTFDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )
        _carry_magic_attr(RLTFAsyncActorRolloutRefWorker.init_model, AsyncActorRolloutRefWorker, "init_model")

        actor_rollout_cls = (
            RLTFAsyncActorRolloutRefWorker
            if config.actor_rollout_ref.rollout.mode == "async"
            else RLTFActorRolloutRefWorker
        )
        ray_worker_group_cls = RayWorkerGroup

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
        mapping = {Role.ActorRollout: global_pool_id, Role.Critic: global_pool_id}

        if config.reward_model.enable:
            from verl.workers.fsdp_workers import RewardModelWorker
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(actor_rollout_cls)
            mapping[Role.RefPolicy] = global_pool_id

        # ---- Reward manager: episode + FM tensor injection ----
        # For the per-step self-distillation (SD) pipeline use main_rltf_sd_ppo instead.
        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name != "episode":
            raise ValueError(
                f"main_rltf_ppo only supports reward_manager=episode, got '{reward_manager_name}'."
            )
        fm_weight = float(config.reward_model.get("fm_weight", 0.0))
        fm_max_seq_len = int(config.reward_model.get("fm_max_seq_len", 512))
        fm_max_n = int(config.reward_model.get("fm_max_n", 64))

        from alphaapollo.core.reward_manager.rltf_fm import RLTFEpisodeRewardManager
        reward_fn = RLTFEpisodeRewardManager(
            tokenizer=tokenizer, num_examine=0,
            fm_weight=fm_weight, fm_max_seq_len=fm_max_seq_len, fm_max_n=fm_max_n,
        )
        val_reward_fn = RLTFEpisodeRewardManager(
            tokenizer=tokenizer, num_examine=1,
            fm_weight=0.0,  # no FM tensors needed during validation
        )

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        assert config.actor_rollout_ref.rollout.n == 1, \
            "In verl+env, keep n=1; GRPO is achieved via env.rollout.n"

        from alphaapollo.core.generation.multi_turn_rollout import TrajectoryCollector
        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset   = create_rl_dataset(config.data.val_files,   config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector,
            envs=envs,
            val_envs=val_envs,
            oe_val_envs=oe_val_envs,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
