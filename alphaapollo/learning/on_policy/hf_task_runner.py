"""AlphaApolloHFTaskRunner: verl TaskRunner that registers AAHFRolloutWorker.

For custom architectures vLLM can't load; generation runs on the in-repo HF rollout
(`rollout.name='hf'`, see `hf_rollout_worker.py`). Mirrors the
parent `add_actor_rollout_worker` (`verl/trainer/main_ppo_v0.py`) except it swaps
`ActorRolloutRefWorker` -> `AAHFRolloutWorker`.

`run()` composes verl's V0 setup primitives and builds the **native RayPPOTrainer**
(single-turn GRPO). No trainer swap is needed: set
`actor_rollout_ref.model.use_remove_padding=false`
so the engine feeds the model padded `[bs,seq]` batches (the nested/jagged path is incompatible
with non-transformer arches), and `rollout.name=hf` for generation.
"""

from __future__ import annotations

from verl.trainer.main_ppo_v0 import BaseTaskRunner


class AlphaApolloHFTaskRunner(BaseTaskRunner):
    """TaskRunner that uses AAHFRolloutWorker (enables rollout.name='hf')."""

    def run(self, config):
        # v0.9.1 decorates its concrete TaskRunner with ray.remote, so the
        # supported inheritance seam is BaseTaskRunner. Keep native dataset,
        # resource and trainer ownership; only worker selection belongs here.
        from omegaconf import OmegaConf
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from verl.trainer.ppo.utils import (
            create_rl_dataset,
            create_rl_sampler,
            need_critic,
            need_reference_policy,
        )
        from verl.utils.config import omega_conf_to_dataclass, validate_config
        from verl.utils.dataset.rl_dataset import collate_fn

        OmegaConf.resolve(config)
        actor_class, worker_group = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_teacher_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_class)
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )
        model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            model.tokenizer,
            model.processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            model.tokenizer,
            model.processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=model.tokenizer,
            processor=model.processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=self.init_resource_pool_mgr(config),
            ray_worker_group_cls=worker_group,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=create_rl_sampler(config.data, train_dataset),
        )
        trainer.init_workers()
        trainer.fit()

    def add_actor_rollout_worker(self, config):
        import ray
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import Role
        from verl.trainer.ppo.utils import need_reference_policy

        from alphaapollo.learning.on_policy.hf_rollout_worker import AAHFRolloutWorker

        actor_rollout_cls = AAHFRolloutWorker
        ray_worker_group_cls = RayWorkerGroup

        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = (
            lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        )
        # GRPO without KL -> no reference policy -> Role.ActorRollout (not ActorRolloutRef).
        if need_reference_policy(config) and not ref_in_actor:
            role = Role.ActorRolloutRef
        else:
            role = Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
        self.mapping[role] = "global_pool"
        return actor_rollout_cls, ray_worker_group_cls
