# Copyright 2026 TMLR Group
# Apache License 2.0
"""Unified entry point for all AlphaApollo RL training pipelines.

Replaces main_rltf_ppo.py, main_rltf_sd_ppo.py, and main_doc_distill_ppo.py.
The active pipeline is selected by a single config key:

    reward_model.reward_manager = "episode" | "fm" | "sd" | "doc_distill"

Pipeline summary
----------------
  episode    — Plain GRPO/RL, no auxiliary loss.  Actor: base DataParallelPPOActor.
  fm         — RL + Tool Feedback Modelling.       Actor: RLTFDataParallelPPOActor.
  sd         — RL + Per-step Self-Distillation.    Actor: RLTFDataParallelPPOActor.
  doc_distill— RL + Document Distillation KL.      Actor: DocDistillDataParallelPPOActor.

All pipelines share the same trainer loop (RayPPOTrainer), environment setup,
and worker infrastructure.  Only the actor variant and reward manager differ.

Config keys per pipeline
------------------------
  fm:          reward_model.fm_weight, fm_max_seq_len, fm_max_n
  sd:          reward_model.sd_weight, sd_max_seq_len
  doc_distill: reward_model.doc_distill_weight, doc_distill_max_seq_len
               actor_rollout_ref.actor.doc_distill_micro_batch_size

Constraints (all pipelines)
----------------------------
  · reward_model.launch_reward_fn_async must be False (default).
    Auxiliary tensors are attached to batch.meta_info as a side-effect during
    reward computation; the async path serialises the batch and loses them.
  · Only fsdp / fsdp2 actor strategies are supported.

Usage
-----
  python -m alphaapollo.core.generation.verl.trainer.main_alphaapollo_ppo \\
      reward_model.reward_manager=doc_distill \\
      reward_model.doc_distill_weight=0.1 \\
      [other hydra overrides]
"""

import hydra
import ray

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_alphaapollo_ppo(config)


def run_alphaapollo_ppo(config) -> None:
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
    runner = AlphaApolloTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class AlphaApolloTaskRunner:
    def run(self, config):
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # ── Validate constraints ────────────────────────────────────────────────
        mode = config.reward_model.get("reward_manager", "episode")
        valid_modes = ("episode", "fm", "sd", "doc_distill")
        if mode not in valid_modes:
            raise ValueError(
                f"reward_model.reward_manager must be one of {valid_modes}, got '{mode}'."
            )

        if config.reward_model.get("launch_reward_fn_async", False):
            raise ValueError(
                "main_alphaapollo_ppo requires reward_model.launch_reward_fn_async=False. "
                "Auxiliary tensors are attached to batch.meta_info during reward "
                "computation and would be lost if the batch were serialised for a Ray "
                "remote call."
            )

        assert config.actor_rollout_ref.actor.strategy in ("fsdp", "fsdp2"), \
            "main_alphaapollo_ppo only supports fsdp/fsdp2 actor strategy."
        assert config.critic.strategy in ("fsdp", "fsdp2")

        assert config.actor_rollout_ref.rollout.n == 1, \
            "In verl+env, keep rollout.n=1; GRPO group size is controlled by env.rollout.n"

        # ── Model path ─────────────────────────────────────────────────────────
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        # ── Environments ───────────────────────────────────────────────────────
        from alphaapollo.core.environments import make_envs
        envs, val_envs = make_envs(config)

        oe_val_envs = None
        if config.data.get("oe_val_files", None):
            oe_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            from omegaconf import open_dict
            with open_dict(oe_config):
                oe_config.env.max_steps = 1
                if hasattr(oe_config.env, "history_length"):
                    oe_config.env.history_length = 0
                # Disable tool sub-systems for OE single-turn eval (medical env only)
                if hasattr(oe_config.env, "medical_training"):
                    oe_config.env.medical_training.enable_med_search = False
                    oe_config.env.medical_training.enable_drug_kb = False
                    oe_config.env.medical_training.enable_guideline_search = False
                if hasattr(oe_config.env, "seed"):
                    oe_config.env.seed = oe_config.env.seed + 2000
                # OE pass@4: env needs 4× slots
                oe_config.data.val_batch_size = config.data.val_batch_size * 4
            oe_val_envs = make_envs(oe_config)[1]

        # ── Tokenizer / processor ──────────────────────────────────────────────
        from verl.utils import hf_processor, hf_tokenizer
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name == "vllm":
            from verl.utils.vllm_utils import is_version_ge
            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA requires vllm >= 0.7.3")

        # ── Worker classes ─────────────────────────────────────────────────────
        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import (
            ActorRolloutRefWorker,
            AsyncActorRolloutRefWorker,
            CriticWorker,
        )
        from verl.single_controller.ray.base import MAGIC_ATTR as _MAGIC_ATTR

        def _carry_magic_attr(child_method, parent_cls, method_name):
            """Propagate verl's dispatch MAGIC_ATTR from parent to child override."""
            parent_method = getattr(parent_cls, method_name, None)
            if parent_method and hasattr(parent_method, _MAGIC_ATTR):
                setattr(child_method, _MAGIC_ATTR, getattr(parent_method, _MAGIC_ATTR))
            return child_method

        def _make_actor_worker(base_cls, actor_swap_fn):
            """Return an ActorRolloutRefWorker subclass that swaps self.actor after init.

            actor_swap_fn(self) is called only on actor ranks (_is_actor=True).
            If actor_swap_fn is None, the base class is returned unchanged.
            """
            if actor_swap_fn is None:
                return base_cls

            class _CustomActorWorker(base_cls):
                def init_model(self):
                    super().init_model()
                    if self._is_actor:
                        actor_swap_fn(self)

            _carry_magic_attr(_CustomActorWorker.init_model, base_cls, "init_model")
            return _CustomActorWorker

        # Determine which actor to inject based on the pipeline mode
        def _alphaapollo_swap(worker):
            from alphaapollo.core.generation.verl.workers.actor.alphaapollo_dp_actor import (
                AlphaApolloDataParallelPPOActor,
            )
            worker.actor = AlphaApolloDataParallelPPOActor(
                config=worker.config.actor,
                actor_module=worker.actor_module_fsdp,
                actor_optimizer=worker.actor_optimizer,
            )

        # fm, sd, doc_distill all use the unified actor; episode uses base class
        _fm_swap          = _alphaapollo_swap
        _sd_swap          = _alphaapollo_swap
        _doc_distill_swap = _alphaapollo_swap

        _swap_fn = {
            "episode": None,
            "fm": _fm_swap,
            "sd": _sd_swap,
            "doc_distill": _doc_distill_swap,
        }[mode]

        actor_rollout_cls = _make_actor_worker(
            AsyncActorRolloutRefWorker
            if config.actor_rollout_ref.rollout.get("mode") == "async"
            else ActorRolloutRefWorker,
            _swap_fn,
        )

        # ── Ray role / resource pool ────────────────────────────────────────────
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

        # ── Reward managers ────────────────────────────────────────────────────
        if mode == "fm":
            fm_weight      = float(config.reward_model.get("fm_weight", 0.0))
            fm_max_seq_len = int(config.reward_model.get("fm_max_seq_len", 512))
            fm_max_n       = int(config.reward_model.get("fm_max_n", 64))
            from alphaapollo.core.reward_manager.rltf_fm import RLTFEpisodeRewardManager
            reward_fn = RLTFEpisodeRewardManager(
                tokenizer=tokenizer, num_examine=0,
                fm_weight=fm_weight, fm_max_seq_len=fm_max_seq_len, fm_max_n=fm_max_n,
            )
            val_reward_fn = RLTFEpisodeRewardManager(
                tokenizer=tokenizer, num_examine=1,
                fm_weight=0.0,
            )

        elif mode == "sd":
            sd_weight      = float(config.reward_model.get("sd_weight", 0.0))
            sd_max_seq_len = int(config.reward_model.get("sd_max_seq_len", 4096))
            from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
            from alphaapollo.core.reward_manager.rltf_sd import RLTFSDRewardManager
            reward_fn = RLTFSDRewardManager(
                inner_rm=EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False),
                tokenizer=tokenizer,
                sd_weight=sd_weight,
                sd_max_seq_len=sd_max_seq_len,
            )
            val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        elif mode == "doc_distill":
            doc_distill_weight      = float(config.reward_model.get("doc_distill_weight", 0.0))
            doc_distill_max_seq_len = int(config.reward_model.get("doc_distill_max_seq_len", 4096))
            from alphaapollo.core.reward_manager.doc_distill_reward_manager import DocDistillEpisodeRewardManager
            reward_fn = DocDistillEpisodeRewardManager(
                tokenizer=tokenizer, num_examine=0,
                doc_distill_weight=doc_distill_weight,
                doc_distill_max_seq_len=doc_distill_max_seq_len,
            )
            val_reward_fn = DocDistillEpisodeRewardManager(
                tokenizer=tokenizer, num_examine=1,
                doc_distill_weight=0.0,
            )

        else:  # "episode" — plain RL, no auxiliary loss
            from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
            reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
            val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        # ── Datasets / sampler ─────────────────────────────────────────────────
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset   = create_rl_dataset(config.data.val_files,   config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # ── Trajectory collector ───────────────────────────────────────────────
        from alphaapollo.core.generation.multi_turn_rollout import TrajectoryCollector
        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        # ── Trainer ────────────────────────────────────────────────────────────
        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec, mapping=mapping
        )
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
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
