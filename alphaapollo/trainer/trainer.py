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

import os
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto                                            # [PUB]
from verl.protocol import pad_dataproto_to_divisor                    # [PUB] 变长 batch 补齐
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

        # [MINE] CODA-05: CoDaLearning even/odd dual-update — wrap train_dataloader
        # so each batch is yielded twice (DuplicateBatchDataLoader) and correct
        # the step count accordingly (Pitfall 3 — total_training_steps is derived
        # from len(train_dataloader) in the base __init__ at ray_trainer.py:438-443,
        # BEFORE this wrap; doubling the loader without doubling the step count
        # would make is_last_step fire at half the intended duplicated-batch count).
        if str(self.config.algorithm.adv_estimator) == "codapo":
            from alphaapollo.trainer.codapo import DuplicateBatchDataLoader, validate_codapo_config
            _cf = self.config.get("alphaapollo", {}).get("codapo", {})
            validate_codapo_config(_cf.get("percentile", 0.75), _cf.get("repeat_count", 4))
            self.train_dataloader = DuplicateBatchDataLoader(self.train_dataloader)
            self.total_training_steps *= 2
            self._codapo_next_keys = None  # even→odd state: set of tuple(raw_prompt_ids)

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

        # [MINE] CODA-05: CoDaLearning even/odd dispatch state. _batch_idx counts
        # raw (post-DuplicateBatchDataLoader) dataloader yields — even index =
        # "prepare" step (full B + top-K selection), odd index = "apply" step
        # (focused subset S + second policy update on the SAME duplicated batch).
        _codapo = str(self.config.algorithm.adv_estimator) == "codapo"
        _batch_idx = 0

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:                  # [PRIV] 属性
                metrics, timing_raw = {}, {}
                _is_even = (_batch_idx % 2 == 0)                       # [MINE] CODA-05 even/odd dispatch
                _batch_idx += 1
                batch: DataProto = DataProto.from_single_dict(batch_dict)   # [PUB]
                batch.non_tensor_batch["uid"] = np.array(
                    [str(__import__("uuid").uuid4()) for _ in range(len(batch.batch))], dtype=object
                )                                                     # [MINE] prompt uid，GRPO 分组靠它

                # [MINE] CODA-05 odd-step reorganization — reorganize the PRE-rollout
                # batch (built from the duplicated batch_dict) onto the focused subset
                # S selected on the prior even step, BEFORE _get_env_gen_batch pops
                # env_kwargs for rollout (rollout_loop.py:473 pops it INSIDE
                # multi_turn_loop — i.e. AFTER this call site, so env_kwargs["question"]
                # is intact here, identically to where v2 ran the same match — see
                # codapo.reorganize_batch_for_odd_step docstring "DEVIATION" note for
                # the full Rule-1 correction of RESEARCH Q2's raw_prompt_ids premise,
                # which the live GPU run proved false (raw_prompt_ids does not exist
                # on this pre-rollout batch — it is built per-step from observation
                # text inside rollout_loop.preprocess_batch, not by RLHFDataset).
                # uid is regenerated every iteration (line above — differs across the
                # two DuplicateBatchDataLoader yields) so matching MUST use question
                # text (env_kwargs["question"], mirrored against anchor_obs on the
                # even-step recording side — both are the env's raw question string).
                if _codapo and not _is_even and self._codapo_next_keys:
                    from alphaapollo.trainer.codapo import reorganize_batch_for_odd_step
                    _rc = int(self.config.alphaapollo.codapo.get("repeat_count", 4))
                    batch = reorganize_batch_for_odd_step(batch, self._codapo_next_keys, _rc)

                gen_batch = self._get_env_gen_batch(batch)            # [MINE] env-driven (sizes batch)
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

                    # [MINE] 每step一行 → 变长行数；verl 的 dp dispatch 按 dp_size chunk、
                    # update_actor 按 ppo_mini_batch_size 切，都要求整除。补到
                    # ppo_mini_batch_size 的整数倍（其本身是 dp_size 的整数倍），
                    # 并把 padding 行的 response_mask 置 0（不贡献 loss/advantage）。
                    _pad_divisor = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                    batch, _pad_size = pad_dataproto_to_divisor(batch, _pad_divisor)   # [PUB]
                    if _pad_size > 0:
                        batch.batch["response_mask"][-_pad_size:] = 0

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)   # [PRIV]
                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1).tolist()
                    # [PUB] actor compute_log_prob 按 1/temperature 缩放 logits 对齐 rollout
                    # 采样（verl 原生 fit 同款，ray_trainer.py:1436）。env 驱动 batch 的
                    # meta_info 不带 temperature，这里补上。
                    batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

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

                        # [MINE] CODA-02: codapo needs `batch` injected (R-01) — verl's native
                        # dispatch (ray_trainer.py:246-280) only passes `batch` for gdpo. The
                        # non-codapo branch below stays byte-identical to the prior call
                        # (regression-safe — VERIFY-01 / grpo runs unaffected).
                        _adv_est = str(self.config.algorithm.adv_estimator)
                        if _adv_est == "codapo":
                            from alphaapollo.trainer.codapo import _compute_advantage_codapo
                            _aa_codapo = self.config.get("alphaapollo", {}).get("codapo", {})
                            batch = _compute_advantage_codapo(batch, self.config.algorithm, _aa_codapo)

                            # [MINE] CODA-05 even-step top-K selection — AFTER advantages/
                            # codapo_weights are computed. Record selected rows' KEY =
                            # the env's raw question-text string (`anchor_obs` —
                            # env_manager.py:96 `"anchor": obs.copy()`, == obs returned
                            # by env.reset(), which IS the question text for the
                            # non-multimodal informal-math env — env.py:46-49,188 sets
                            # self.question = extras["question"] and returns it as obs).
                            # This is the SAME string as `env_kwargs[i]["question"]`
                            # matched on the odd-step side (reorganize_batch_for_odd_step) —
                            # mirrors v2's verbatim question-text matching end-to-end.
                            #
                            # [DEVIATION — Rule 1 bug fix, post-GPU-run correction]
                            # RESEARCH Q2 concluded the key must be tuple(raw_prompt_ids);
                            # the live GPU run proved that premise false — raw_prompt_ids
                            # is built fresh per (trajectory,step) from OBSERVATION TEXT
                            # inside rollout_loop.preprocess_batch (not by RLHFDataset,
                            # not stable pre-rollout, not equal to the dataset prompt).
                            # See codapo.reorganize_batch_for_odd_step docstring for the
                            # full correction — both sides of the even→odd handoff now
                            # use the question-text string consistently.
                            if _is_even and "codapo_weights" in batch.batch:
                                from alphaapollo.trainer.codapo import top_k_codapo_questions
                                _pct = float(self.config.alphaapollo.codapo.get("percentile", 0.75))
                                _top_uids = top_k_codapo_questions(
                                    batch.batch["codapo_weights"], batch.non_tensor_batch["uid"], _pct
                                )
                                _anchor = batch.non_tensor_batch["anchor_obs"]
                                _uids = list(batch.non_tensor_batch["uid"])
                                _sel = set(_top_uids)
                                # WR-01: match the v2 oracle's first-row-per-uid recording
                                # (ray_trainer.py: `if uid not in uid_to_question`). In v3's
                                # 每步一行 batch a selected uid spans multiple step-rows; only the
                                # first row's anchor_obs is the initial-step question text, while
                                # k>0 rows may carry intermediate env observations. Collecting
                                # every row (set-comprehension) would inject non-question strings
                                # into the odd-step matching set; record only the first per uid.
                                _uid_to_key = {}
                                for i, u in enumerate(_uids):
                                    if u in _sel and u not in _uid_to_key:
                                        _uid_to_key[u] = _anchor[i]
                                self._codapo_next_keys = set(_uid_to_key.values())
                                metrics["episode/codapo_selected_count"] = len(_top_uids)
                        else:
                            batch = compute_advantage(                # [PUB] ← 和 verl 原生 fit() 同一调用
                                batch,
                                adv_estimator=_adv_est,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                                config=self.config.algorithm,
                            )
                        # [MINE] TRAINER-06: episode-level metrics wired into logged metrics
                        metrics.update(aa_metrics.compute_episode_metrics(batch))
                        # [MINE] BASE-01: opt-in frozen-baseline capture (env-var-guarded,
                        # default training behavior unchanged when AA_BASELINE_DIR unset)
                        if os.environ.get("AA_BASELINE_DIR"):
                            from alphaapollo.trainer.baseline_capture import dump_baseline_step
                            dump_baseline_step(batch, metrics, os.environ["AA_BASELINE_DIR"], self.global_steps)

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

    # ------------------------------------------------------ _get_env_gen_batch
    def _get_env_gen_batch(self, batch: DataProto) -> DataProto:      # [MINE]
        """Build the gen_batch for the env-driven rollout (verl 0.9 contract).

        verl 0.9 moved tokenization into the rollout/AgentLoop, so RLHFDataset yields
        raw_prompt + a placeholder `dummy_tensor` instead of input_ids. The base
        `_get_gen_batch()` pops zero tensor keys, leaving `gen_batch.batch` empty/None —
        but the AlphaApollo rollout sizes the batch with `len(gen_batch.batch)`
        (multi_turn_rollout/rollout_loop.py:450). So we pop the sizing tensor
        (`dummy_tensor`) into gen_batch and carry every non-reward non_tensor key
        (env_kwargs, raw_prompt, ...) the env reset / rollout need, re-attaching the
        reward keys afterwards (same key policy as the base helper).
        """
        reward_keys = {"data_source", "reward_model", "extra_info", "uid"} & set(batch.non_tensor_batch.keys())
        non_tensor_pop = list(set(batch.non_tensor_batch.keys()) - reward_keys)
        batch_pop = ["dummy_tensor"] if "dummy_tensor" in batch.batch.keys() else list(batch.batch.keys())
        gen_batch = batch.pop(batch_keys=batch_pop, non_tensor_batch_keys=non_tensor_pop)
        # re-attach reward keys (data_source/reward_model/extra_info/uid) for scoring/grouping
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)
        return gen_batch

    # ------------------------------------------------------------------ _validate
    def _validate(self, merged: bool = False):                        # [MINE] override
        """Validate on val_envs using multi_turn_loop (is_train=False).

        1:1 port of the fork _validate() (D-08) with two AlphaApollo-specific edits:
          (1) rollout seam: multi_turn_loop(val_envs, is_train=False) replaces generate_sequences.
          (2) metric aggregation: fork tool_calling/traj_uid/success_rate dicts +
              compute_episode_metrics(episode/* keys, D-08 absent-safe).

        Scoring: the new trainer has no val_reward_fn; self.reward_fn (EpisodeRewardManager)
        is used for rule-reward val scoring when rm_scores is absent from the output batch.
        When rm_scores is already present in the multi_turn_loop output (the normal path, since
        multi_turn_loop pre-bakes them), reward_fn is not called — same pattern as fit().
        """
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:                         # [PRIV] base-class attribute
            test_batch = DataProto.from_single_dict(test_data)       # [PUB]

            # repeat test batch (fork verbatim)
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n,
                interleave=True,
            )

            # we only do validation on rule-based rm (fork verbatim)
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch.get("reward_model", {}).get("style") == "model":
                return {}

            # prompt uid — GRPO grouping relies on it; mirror fit() (verl 0.9 contract)
            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(__import__("uuid").uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # Store original inputs for the val-generation table. verl 0.9 moved
            # tokenization into the rollout/AgentLoop, so the dataset yields raw_prompt
            # (non_tensor) instead of input_ids in batch — derive input text from raw_prompt.
            for item in test_batch:
                rp = item.non_tensor_batch.get("raw_prompt", None)
                sample_inputs.append(str(rp) if rp is not None else "")

            # Build test_gen_batch exactly as fit() does (verl 0.9 env-driven contract):
            # _get_env_gen_batch pops the dummy_tensor for sizing + env_kwargs/raw_prompt,
            # so multi_turn_loop's len(gen_batch.batch) works. The fork's manual
            # batch.pop(["input_ids", ...]) assumed verl 0.3's tokenizing dataset (D-08 drift).
            test_gen_batch = self._get_env_gen_batch(test_batch)     # [MINE]

            # meta_info: Phase-3 D-03 validate=True sampling branch (fork verbatim + global_steps)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # ============ AlphaApollo rollout seam (D-08, ONLY structural swap) ============
            # Replaces fork's commented pad/generate_sequences/unpad block.
            # actor_rollout_wg is optional (default None, Phase 3); is_train=False and
            # envs=self.val_envs are mandatory — this consumes the validate=True branch (D-03).
            test_output_gen_batch = self.traj_collector.multi_turn_loop(  # [MINE]
                gen_batch=test_gen_batch,
                envs=self.val_envs,
                is_train=False,
            )
            print("validation generation end")

            del test_batch
            test_batch = test_output_gen_batch

            # Store generated outputs (fork verbatim)
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # Scoring: reward_fn as val_reward_fn (no val_reward_fn in new trainer)      [MINE]
            # multi_turn_loop pre-bakes rm_scores — use them directly; fall back to reward_fn.
            if "rm_scores" in test_batch.batch:
                reward_tensor = test_batch.batch["rm_scores"]         # pre-baked path (normal)
            else:
                reward_tensor = self.reward_fn(test_batch, return_dict=True)["reward_tensor"]  # [MINE]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(
                test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])
            )
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch["tool_callings"])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch["traj_uid"])

            # success rate (fork verbatim)
            for k in test_batch.non_tensor_batch.keys():
                if "success_rate" in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], (
                            f"not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, "
                            f"{i}: {test_batch.non_tensor_batch[k][i]}"
                        )

        self._maybe_log_val_generations(                              # [PRIV] base-class helper
            inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores
        )

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)

        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source (fork verbatim)
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source — unique-traj dedup (fork verbatim)
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f"val/{data_source}/test_score"] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f"val/{data_source}/tool_call_count/mean"] = np.mean(tool_calls)
            metric_dict[f"val/{data_source}/tool_call_count/max"] = np.max(tool_calls)
            metric_dict[f"val/{data_source}/tool_call_count/min"] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f"val/{k}"] = v

        # ============ AlphaApollo metric augmentation (D-08, absent-safe) ============
        # Merge episode/* keys from compute_episode_metrics into the returned dict.
        # compute_episode_metrics reads traj_uid/tool_call_count/success from non_tensor_batch;
        # build a synthetic DataProto from the concatenated rollout output to feed it.
        if traj_uid_list:
            import numpy as _np
            _ntb: dict = {"traj_uid": traj_uids}
            if tool_callings is not None:
                _ntb["tool_call_count"] = tool_callings
            # success field: collect per-step success flags if emitted by multi_turn_loop
            # (absent-safe — compute_episode_metrics silently skips missing keys)
            from verl import DataProto as _DP
            import torch as _torch
            _dummy_tensor = _torch.zeros(len(traj_uids), 1)
            from tensordict import TensorDict as _TD
            _ep_batch = _DP(
                batch=_TD({"_dummy": _dummy_tensor}, batch_size=[len(traj_uids)]),
                non_tensor_batch={k: _np.array(v) if not isinstance(v, _np.ndarray) else v
                                  for k, v in _ntb.items()},
            )
            metric_dict.update(aa_metrics.compute_episode_metrics(_ep_batch))  # [MINE] D-08

        return metric_dict


# ======================================================================
# 故意不搬的 verl 原生 fit() 功能（[DROP]）—— 升级时若要启用再回看对应行号：
#   - REMAX baseline 分支            (ray_trainer.py:1450-1494)  仅 adv_estimator=REMAX 用
#   - rollout_correction/bypass mode (ray_trainer.py:1531-1618)  off-policy IS 校正，AlphaApollo on-policy 不需要
#   - spec_decode / gdpo / variance_proxy metrics (fit 尾部)     监控增强，缺了不影响训练
#   - global_profiler 整套          (_start/_stop_profiling)      性能剖析
#   - ESI checkpoint / dump_executor / images_seqlens(多模态)    边角，纯文本 RL 不触发
# ======================================================================
