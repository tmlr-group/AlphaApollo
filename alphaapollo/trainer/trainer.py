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

"""精简版 fit() 骨架 —— 本轮结论版（每step一行 + reward 预铺 + verl 原生 advantage）。

和隔壁 trainer.py（旧重计划版）的区别：
  - advantage 不再用自带 algos.compute_advantage_multi_turn，
    直接调 verl 原生 compute_advantage（默认配置下逐字等价，见 DRIFT.md「为什么能用原生」）。
  - 数据模型保持「每 step 一行」；唯一替换 verl fit() 的就是 union 那一段。

目的：把「override fit() 到底牵动多少 verl 内部符号」摊在明面上，配合 DRIFT.md 看升级面。

每行右侧标注漂移类别：
  [MINE]  AlphaApollo 自有，verl 升级零影响
  [PRIV]  verl 私有方法/属性（下划线或 init_workers 产物），升级需逐一复核签名  ← 真正的 drift
  [PUB]   verl 模块级函数/类（公开面，相对稳定）
  [DROP]  verl 原生 fit() 有、本骨架「故意不搬」的功能（升级时若要启用再回看）
"""

from __future__ import annotations

from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto                                            # [PUB]
from verl.trainer.ppo.ray_trainer import (                           # [PUB] 模块级公开面
    RayPPOTrainer,
    compute_advantage,        # ← 原生 advantage，本骨架的关键简化：不自带
    compute_response_mask,
    apply_kl_penalty,
)
from verl.utils.debug import marked_timer                            # [PUB]
from verl.utils.metric import reduce_metrics                         # [PUB]
from verl.utils.tracking import Tracking                             # [PUB]

from . import algos          # [MINE] 只剩一个小函数 apply_invalid_action_penalty(~25 行)
from . import metrics as aa_metrics  # [MINE] TRAINER-06 episode metrics integration


class AlphaApolloRayPPOTrainer(RayPPOTrainer):
    # ------------------------------------------------------------------ __init__
    def __init__(self, *args, traj_collector=None, envs=None, val_envs=None, **kwargs):
        self.traj_collector = traj_collector          # [MINE]
        self.envs = envs                              # [MINE]
        self.val_envs = val_envs                      # [MINE]
        super().__init__(*args, **kwargs)             # [PRIV] 复用全部 worker/dataloader 初始化

        # [MINE] verl 0.9 基类不收 reward_fn → 子类内部构造（rule reward，无模型 RM）
        from alphaapollo.core.reward_manager import EpisodeRewardManager
        aa = self.config.get("alphaapollo", {})
        self.reward_fn = EpisodeRewardManager(self.tokenizer, num_examine=0,
                                              normalize_by_length=aa.get("normalize_by_length", False))

    # ------------------------------------------------------------------ init_workers
    def init_workers(self):
        super().init_workers()                                        # [PRIV] 建 checkpoint_manager/llm_server_manager/...
        self.traj_collector.llm_client = self.llm_server_manager.get_client()   # [PRIV] 属性 + [MINE] 注入

    # ------------------------------------------------------------------ fit
    def fit(self):
        logger = Tracking(                                            # [PUB]
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        self._load_checkpoint()                                       # [PRIV]
        self.checkpoint_manager.update_weights(self.global_steps)     # [PRIV] P: 初始权重推给 rollout

        if self.config.trainer.get("val_before_train", True):
            logger.log(self._validate(), step=self.global_steps)      # [PRIV] _validate（自身也要 override，见底部）
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:                  # [PRIV] 属性
                metrics, timing_raw = {}, {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)   # [PUB]
                batch.non_tensor_batch["uid"] = np.array(
                    [str(__import__("uuid").uuid4()) for _ in range(len(batch.batch))], dtype=object
                )                                                     # [MINE] prompt uid，GRPO 分组靠它
                gen_batch = self._get_gen_batch(batch)                # [PRIV]
                is_last_step = self.global_steps >= self.total_training_steps   # [PRIV] 属性

                with marked_timer("step", timing_raw):
                    # ============ ① rollout 接缝（MINE）============
                    self.checkpoint_manager.update_weights(self.global_steps)   # [PRIV] P
                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output = self.traj_collector.multi_turn_loop(  # [MINE] 产出「每step一行」
                            gen_batch=gen_batch, envs=self.envs, is_train=True,
                        )                                             #        必带: uid/traj_uid/rm_scores/
                    self.checkpoint_manager.sleep_replicas()          # [PRIV] P    input_ids/attn/resp_mask/pos_ids/
                                                                      #             multi_modal_inputs(可空)
                    # ============ ② union 替换（MINE，就这一行）============
                    batch = gen_batch_output    # ← 取代 verl 的 batch.repeat(n).union(gen_batch_output)

                    # ---- 以下全是逐行无关语义，调 verl 原生/私有，零定制 ----
                    if "response_mask" not in batch.batch:
                        batch.batch["response_mask"] = compute_response_mask(batch)   # [PUB]
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)   # [PRIV]
                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1).tolist()

                    # ============ reward：rm_scores 已由 multi_turn_loop 铺好 ============
                    # 若 multi_turn_loop 没铺 rm_scores，这里补一刀 reward_fn；铺了则直接用。
                    with marked_timer("reward", timing_raw, color="yellow"):
                        if "rm_scores" in batch.batch:
                            reward_tensor = batch.batch["rm_scores"]  # [MINE] 预铺路径
                        else:
                            reward_tensor = self.reward_fn(batch, return_dict=True)["reward_tensor"]  # [MINE]

                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob, _ = self._compute_old_log_prob(batch)   # [PRIV] 返回 (DataProto, mfu)
                        old_log_prob.batch.pop("entropys", None)
                        batch = batch.union(old_log_prob)             # [PUB] union（此处行数天然一致，安全）
                    if self.use_reference_policy:                     # [PRIV] 属性
                        batch = batch.union(self._compute_ref_log_prob(batch))   # [PRIV]
                    if self.use_critic:                               # [PRIV] 属性
                        batch = batch.union(self._compute_values(batch))         # [PRIV]

                    # ============ advantage：verl 原生，零定制（默认配置等价，见 DRIFT.md）============
                    with marked_timer("adv", timing_raw, color="brown"):
                        batch.batch["token_level_scores"] = reward_tensor
                        # [MINE] AlphaApollo 唯一真·算法增量：invalid action penalty（~25 行）
                        aa = self.config.get("alphaapollo", {})
                        if aa.get("use_invalid_action_penalty", False):
                            batch, m = algos.apply_invalid_action_penalty(
                                batch, aa.get("invalid_action_penalty_coef", 0.1))
                            metrics.update(m)
                        if self.config.algorithm.use_kl_in_reward:
                            batch, m = apply_kl_penalty(batch, self.kl_ctrl_in_reward,  # [PUB]+[PRIV]属性
                                                        self.config.algorithm.kl_penalty)
                            metrics.update(m)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        batch = compute_advantage(                    # [PUB] ← 和 verl 原生 fit() 同一调用
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                            config=self.config.algorithm,
                        )
                        # [MINE] TRAINER-06: episode-level metrics wired into logged metrics
                        metrics.update(aa_metrics.compute_episode_metrics(batch))

                    # ============ critic / actor 更新：复用基类 ============
                    if self.use_critic:
                        metrics.update(reduce_metrics(self._update_critic(batch).meta_info["metrics"]))  # [PRIV]
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, color="red"):
                            a_out = self._update_actor(batch)         # [PRIV]
                        metrics.update(reduce_metrics(a_out.meta_info["metrics"]))
                    self.checkpoint_manager.update_weights(self.global_steps)   # [PRIV] P: 训练后推权重

                # checkpoint / validate
                if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                    self._save_checkpoint()                           # [PRIV]
                if self.config.trainer.test_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                    val_metrics = self._validate()                    # [PRIV]
                    last_val_metrics = val_metrics if is_last_step else last_val_metrics
                    metrics.update(val_metrics)

                logger.log(data=metrics, step=self.global_steps)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    return

    # ------------------------------------------------------------------ _validate
    def _validate(self, merged: bool = False):
        # 同 fit 的 rollout 接缝：multi_turn_loop(..., envs=self.val_envs, is_train=False)
        # 聚合 tool_calling / success_rate / traj_uid metric。结构与 fit 同形，省略。
        raise NotImplementedError("port: rollout 段换 multi_turn_loop(val_envs); 其余复用基类")


# ======================================================================
# 故意不搬的 verl 原生 fit() 功能（[DROP]）—— 升级时若要启用再回看对应行号：
#   - REMAX baseline 分支            (ray_trainer.py:1450-1494)  仅 adv_estimator=REMAX 用
#   - rollout_correction/bypass mode (ray_trainer.py:1531-1618)  off-policy IS 校正，AlphaApollo on-policy 不需要
#   - spec_decode / gdpo / variance_proxy metrics (fit 尾部)     监控增强，缺了不影响训练
#   - global_profiler 整套          (_start/_stop_profiling)      性能剖析
#   - ESI checkpoint / dump_executor / images_seqlens(多模态)    边角，纯文本 RL 不触发
# ======================================================================
