# Copyright 2026 TMLR Group
# Apache License 2.0
"""Entry point for the Doc-Distill (Document Distillation) RL training pipeline.

Usage:
    python -m alphaapollo.core.generation.verl.trainer.main_doc_distill_ppo [hydra overrides]

Doc-Distill adds a document-driven KL self-distillation loss on top of standard GRPO,
exploiting the retrieved documents d_i in agentic RAG trajectories as dense training
signals.  For each tool-calling step i, the same model π_θ acts as both:
  · Teacher: conditioned on the full context including d_i
  · Student: d_i attention-masked out of the same context

The distillation loss on the next reasoning step r_{i+1} is:
    L_distill_i = R · KL( π_θ(r_{i+1} | with d_i) ‖ π_θ(r_{i+1} | without d_i) )

and the full objective is:
    L = L_GRPO + λ · Σ_i L_distill_i

No external teacher, no extra rollouts, no additional labelling.

How injection works without modifying ray_trainer / fsdp_workers:
  1. DocDistillEpisodeRewardManager.__call__() builds teacher/student context pairs
     and stores them in batch.meta_info as a side-effect (non-async reward path only).
  2. DocDistillActorRolloutRefWorker.init_model() calls super().init_model() then
     replaces self.actor with DocDistillDataParallelPPOActor, reusing the already-
     initialised FSDP module and optimizer — no double initialisation.
  3. DocDistillDataParallelPPOActor.update_policy() reads doc_distill_tensors from
     meta_info and runs the KL backward after the RL micro-batch loop.

Config keys (under reward_model.*):
  doc_distill_weight      (float) — λ; 0 disables Doc-Distill (pure RL fallback).
  doc_distill_max_seq_len (int)   — max (prompt + response) token length per pair.

Config keys (under actor_rollout_ref.actor.*):
  doc_distill_micro_batch_size (int, default 2) — pairs per KL forward chunk.

Constraints:
  · reward_model.launch_reward_fn_async must be False (default) — tensors are
    attached via side-effect and would be lost if the batch were serialised.
  · Only fsdp / fsdp2 actor strategies are supported (same as main_rltf_ppo.py).
"""

import os

import hydra
import ray

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_doc_distill_ppo(config)


def run_doc_distill_ppo(config) -> None:
    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_LOGGING_LEVEL": "WARN",
                    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                }
            },
            num_cpus=config.ray_init.num_cpus,
        )
    runner = DocDistillTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class DocDistillTaskRunner:
    def run(self, config):
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # Doc-Distill tensors are injected via reward manager side-effect.
        # The async reward path serialises the batch → meta_info modifications lost.
        if config.reward_model.get("launch_reward_fn_async", False):
            raise ValueError(
                "main_doc_distill_ppo requires reward_model.launch_reward_fn_async=False. "
                "Doc-Distill tensors are attached to batch.meta_info during reward "
                "computation and would be lost if the batch were serialised for a Ray "
                "remote call."
            )

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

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

        # ── Worker classes ──────────────────────────────────────────────────────
        assert config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"], \
            "main_doc_distill_ppo only supports fsdp/fsdp2 actor strategy."
        assert config.critic.strategy in ["fsdp", "fsdp2"]

        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

        from verl.single_controller.ray.base import MAGIC_ATTR as _MAGIC_ATTR

        def _carry_magic_attr(child_method, parent_cls, method_name):
            """Copy MAGIC_ATTR from parent to child so verl's dispatcher sees it."""
            parent_method = getattr(parent_cls, method_name, None)
            if parent_method and hasattr(parent_method, _MAGIC_ATTR):
                setattr(child_method, _MAGIC_ATTR, getattr(parent_method, _MAGIC_ATTR))
            return child_method

        class DocDistillActorRolloutRefWorker(ActorRolloutRefWorker):
            """Calls super().init_model() then swaps actor for the Doc-Distill variant.

            super().init_model() creates self.actor as DataParallelPPOActor.
            We immediately replace it with DocDistillDataParallelPPOActor, reusing
            the already-initialised FSDP module and optimizer — no double init.
            """
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from alphaapollo.core.generation.verl.workers.actor.doc_distill_dp_actor import (
                        DocDistillDataParallelPPOActor,
                    )
                    self.actor = DocDistillDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )
        _carry_magic_attr(DocDistillActorRolloutRefWorker.init_model, ActorRolloutRefWorker, "init_model")

        class DocDistillAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
            def init_model(self):
                super().init_model()
                if self._is_actor:
                    from alphaapollo.core.generation.verl.workers.actor.doc_distill_dp_actor import (
                        DocDistillDataParallelPPOActor,
                    )
                    self.actor = DocDistillDataParallelPPOActor(
                        config=self.config.actor,
                        actor_module=self.actor_module_fsdp,
                        actor_optimizer=self.actor_optimizer,
                    )
        _carry_magic_attr(DocDistillAsyncActorRolloutRefWorker.init_model, AsyncActorRolloutRefWorker, "init_model")

        actor_rollout_cls = (
            DocDistillAsyncActorRolloutRefWorker
            if config.actor_rollout_ref.rollout.mode == "async"
            else DocDistillActorRolloutRefWorker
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

        # ── Reward manager: episode + Doc-Distill tensor injection ─────────────
        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name != "episode":
            raise ValueError(
                f"main_doc_distill_ppo only supports reward_manager=episode, "
                f"got '{reward_manager_name}'."
            )
        doc_distill_weight      = float(config.reward_model.get("doc_distill_weight", 0.0))
        doc_distill_max_seq_len = int(config.reward_model.get("doc_distill_max_seq_len", 4096))

        from alphaapollo.core.reward_manager.doc_distill_reward_manager import DocDistillEpisodeRewardManager
        reward_fn = DocDistillEpisodeRewardManager(
            tokenizer=tokenizer,
            num_examine=0,
            doc_distill_weight=doc_distill_weight,
            doc_distill_max_seq_len=doc_distill_max_seq_len,
        )
        val_reward_fn = DocDistillEpisodeRewardManager(
            tokenizer=tokenizer,
            num_examine=1,
            doc_distill_weight=0.0,  # no KL tensors needed during validation
        )

        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec, mapping=mapping
        )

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
