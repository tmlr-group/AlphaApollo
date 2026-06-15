# Copyright 2026 TMLR Group
# Apache License 2.0
"""Entry point for the RLTF-SD (Self-Distillation) pipeline.

Usage:
    python -m alphaapollo.core.generation.verl.trainer.main_rltf_sd_ppo  [hydra overrides]

How SD injection works without touching ray_trainer / dp_actor / fsdp_workers:
  1. RLTFEpisodeRewardManager.__call__() builds per-step SD tensors (one
     (x_{k-1}, y_k) pair per tool-call step, GRPO group-normalised advantage)
     and stores them in batch.meta_info as a side-effect during reward
     computation (non-async path).
  2. RLTFActorRolloutRefWorker.init_model() calls super().init_model() (which
     creates a plain DataParallelPPOActor) then replaces self.actor with
     RLTFDataParallelPPOActor reusing the same FSDP module + optimizer.
  3. RLTFDataParallelPPOActor.update_policy() reads sd_tensors from meta_info
     and runs the SD backward after the RL micro-batch loop:
         L_SD = A_i * (-log pi(y_k | x_{k-1}))

This entry point drives the per-step self-distillation objective only — FM is
disabled here. For the FM pipeline use main_rltf_ppo.

Config:
  reward_model.sd_weight      (float) — λ_SD; 0 disables SD entirely.
  reward_model.sd_max_seq_len (int)   — max token length for SD sequences (default 4096).

Constraints:
  reward_model.launch_reward_fn_async must be False (default) — SD tensors are
  attached via side-effect and would be lost if the batch were serialised for a
  Ray remote call.
"""

import os

import hydra
import ray

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_rltf_sd_ppo(config)


def run_rltf_sd_ppo(config) -> None:
    if not ray.is_initialized():
        ray.init(
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true"}},
            num_cpus=config.ray_init.num_cpus,
        )
    runner = RLTFSDTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class RLTFSDTaskRunner:
    def run(self, config):
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # SD tensors are injected via reward manager side-effect — async reward
        # path serialises the batch, losing any meta_info modifications.
        if config.reward_model.get("launch_reward_fn_async", False):
            raise ValueError(
                "main_rltf_sd_ppo requires reward_model.launch_reward_fn_async=False. "
                "SD tensors are attached to batch.meta_info during reward computation "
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
            "main_rltf_sd_ppo only supports fsdp/fsdp2 actor strategy."
        assert config.critic.strategy in ["fsdp", "fsdp2"]

        from verl.single_controller.ray import RayWorkerGroup
        from verl.single_controller.base.decorator import Dispatch, register
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

        class RLTFSDActorRolloutRefWorker(ActorRolloutRefWorker):
            """Calls super().init_model() then swaps the actor for the RLTF variant.

            super().init_model() creates self.actor as DataParallelPPOActor.
            We immediately replace it with RLTFDataParallelPPOActor, reusing the
            already-initialised FSDP module and optimizer — no double initialisation.
            The @register decorator must be re-applied on the override, otherwise
            Ray WorkerGroup loses the ONE_TO_ALL dispatch registration and the
            subclass init_model is never called on all ranks.
            """
            @register(dispatch_mode=Dispatch.ONE_TO_ALL)
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from verl.workers.actor.rltf_dp_actor import RLTFDataParallelPPOActor
                    self.actor = RLTFDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )

        class RLTFSDAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
            @register(dispatch_mode=Dispatch.ONE_TO_ALL)
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from verl.workers.actor.rltf_dp_actor import RLTFDataParallelPPOActor
                    self.actor = RLTFDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )

        actor_rollout_cls = (
            RLTFSDAsyncActorRolloutRefWorker
            if config.actor_rollout_ref.rollout.mode == "async"
            else RLTFSDActorRolloutRefWorker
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

        # ---- Reward manager: episode reward + SD tensor injection wrapper ----
        # rltf_sd.RLTFSDRewardManager owns all SD-related logic and wraps a
        # plain EpisodeRewardManager as the inner RM (FM is not used here).
        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name != "episode":
            raise ValueError(
                f"main_rltf_sd_ppo only supports reward_manager=episode, got '{reward_manager_name}'."
            )
        sd_weight = float(config.reward_model.get("sd_weight", 0.0))
        sd_max_seq_len = int(config.reward_model.get("sd_max_seq_len", 4096))

        from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
        from alphaapollo.core.reward_manager.rltf_sd import RLTFSDRewardManager

        reward_fn = RLTFSDRewardManager(
            inner_rm=EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False),
            tokenizer=tokenizer,
            sd_weight=sd_weight,
            sd_max_seq_len=sd_max_seq_len,
        )
        # No auxiliary tensors during validation — use the bare inner RM.
        val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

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
