"""PoC 骨架 (E)：multi_turn_loop 异步重写。

迁移时合入 alphaapollo/core/generation/multi_turn_rollout/rollout_loop.py。

要点（灰色区 E）：verl 0.9 训练/生成分离。
- 旧: actor_rollout_wg.generate_sequences(DataProto) -> DataProto   (同步, hybrid)
- 新: await llm_client.generate(request_id, prompt_ids, sampling_params) -> TokenOutput  (异步, 按请求)

参考来源：
- verl 0.9 server client: verl/workers/rollout/llm_server.py  (LLMServerClient.generate)
- verl 0.9 TokenOutput:    verl/workers/rollout/replica.py    (.token_ids, .log_probs)
- verl 0.9 单轮 pattern:   verl/experimental/agent_loop/agent_loop.py  (ToolAgentLoop.run)
- sync→async 桥接:         verl/utils/ray_utils.py  (auto_await / get_event_loop)
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn   # 必须用 verl 0.9 版(np.fromiter)
from verl.utils.ray_utils import get_event_loop         # 桥接工具


# ============================================================================
# TokenOutput -> DataProto 组装（E 核心，已实现，非 TODO）
# 约定（verl 文本）：prompt 左填充、response 右填充；position_ids 由 attention_mask 推。
# ============================================================================
def _assemble_one_row(
    prompt_ids: list[int],
    response_ids: list[int],
    log_probs: list[float] | None,
    *,
    pad_id: int,
    max_prompt_len: int,
    max_resp_len: int,
) -> dict[str, torch.Tensor]:
    """单个 (prompt, TokenOutput) → 一行的张量字段（每step一行的「一行」）。"""
    p = prompt_ids[-max_prompt_len:]                 # 超长截左（保留最近 obs）
    r = response_ids[:max_resp_len]                  # 超长截右
    lp = (log_probs or [0.0] * len(response_ids))[:max_resp_len]

    n_lpad, n_rpad = max_prompt_len - len(p), max_resp_len - len(r)
    prompts = [pad_id] * n_lpad + p                  # 左填充
    responses = r + [pad_id] * n_rpad                # 右填充
    rollout_log_probs = lp + [0.0] * (max_resp_len - len(lp))
    input_ids = prompts + responses
    attention_mask = [0] * n_lpad + [1] * len(p) + [1] * len(r) + [0] * n_rpad

    am = torch.tensor(attention_mask, dtype=torch.long)
    position_ids = torch.clamp(am.cumsum(dim=-1) - 1, min=0)   # 左填充安全的 position id
    return {
        "prompts": torch.tensor(prompts, dtype=torch.long),
        "responses": torch.tensor(responses, dtype=torch.long),
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": am,
        "position_ids": position_ids,
        "rollout_log_probs": torch.tensor(rollout_log_probs, dtype=torch.float),
        "rm_scores": torch.zeros(max_resp_len, dtype=torch.float),   # slot only; Phase 5 fills values
    }


def assemble_step_dataproto(
    prompt_ids_list: list[list[int]],
    token_outputs: list,                 # list[TokenOutput]
    *,
    uids: list,
    traj_uids: list,
    data_sources: list,
    pad_id: int,
    max_prompt_len: int,
    max_resp_len: int,
) -> DataProto:
    """List[TokenOutput] → 「每step一行」DataProto，字段对齐旧 generate_sequences 输出。

    走 collate_fn(np.fromiter) + from_single_dict，与数据格式 gate 完全同一条路径，
    所以组装结果天然满足 to_tensordict 契约。
    """
    rows = []
    for pids, out, uid, tuid, ds in zip(
        prompt_ids_list, token_outputs, uids, traj_uids, data_sources, strict=True
    ):
        row = _assemble_one_row(
            list(pids), list(out.token_ids), out.log_probs,
            pad_id=pad_id, max_prompt_len=max_prompt_len, max_resp_len=max_resp_len,
        )
        row.update(uid=uid, traj_uid=tuid, data_source=ds)   # non_tensor
        rows.append(row)
    return DataProto.from_single_dict(collate_fn(rows))


def _build_sampling_params(config, meta_info=None, validate: bool = False) -> dict[str, Any]:
    """meta_info(do_sample/validate) + rollout.* → verl 0.9 sampling_params dict (full fork parity, D-03)."""
    rc = config.actor_rollout_ref.rollout
    meta_info = meta_info or {}
    do_sample = meta_info.get("do_sample", True)
    validate = validate or meta_info.get("validate", False)

    params: dict[str, Any] = {
        "logprobs": True,                                  # 关键：保 rollout_log_probs 指标 (TokenOutput.log_probs)
        "max_new_tokens": rc.response_length,              # = rollout.response_length (closes the scaffold TODO)
        "n": 1,                                            # GRPO via env.rollout.n; verl rollout.n MUST be 1
    }
    if not do_sample:                                      # greedy override (fork: do_sample=False branch)
        params.update(temperature=0.0, top_p=1.0, top_k=-1)
    elif validate:                                         # validate branch: val_kwargs.* (SamplingConfig has no rep_pen/seed)
        vk = rc.val_kwargs
        params.update(temperature=vk.temperature,
                      top_p=getattr(vk, "top_p", 1.0),
                      top_k=getattr(vk, "top_k", -1))
    else:                                                  # train branch: full rollout.* parity
        params.update(temperature=rc.temperature,
                      top_p=getattr(rc, "top_p", 1.0),
                      top_k=getattr(rc, "top_k", -1),
                      repetition_penalty=getattr(rc, "repetition_penalty", 1.0))
        seed = getattr(rc, "seed", None)                   # fork: config.get("seed", 0); only set if present
        if seed is not None:
            params["seed"] = seed
    return params


class AsyncTrajectoryMixin:
    """混入 TrajectoryCollector。负责把单步批量生成从同步 worker 调用
    改成异步 LLMServerClient 调用。"""

    # 由 TrajectoryCollector.__init__ 注入：
    #   self.config, self.tokenizer, self.processor
    #   self.llm_client   <- 来自 trainer.llm_server_manager.get_client()

    async def _generate_one(self, prompt_ids: list[int], sampling_params: dict):
        """单请求异步生成。返回 TokenOutput。"""
        return await self.llm_client.generate(
            request_id=uuid.uuid4().hex,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
        )

    async def _generate_batch_async(self, batch_prompt_ids: list[list[int]], sampling_params):
        """整步批量并发生成（替代旧 actor_rollout_wg.generate_sequences(batch)）。"""
        tasks = [self._generate_one(pids, sampling_params) for pids in batch_prompt_ids]
        return await asyncio.gather(*tasks)   # List[TokenOutput]

    def generate_step(self, batch: DataProto, validate: bool = False) -> DataProto:
        """同步入口（从同步 multi_turn_loop 调用），内部跑异步并发。

        替代 rollout_loop.py:343-346 的:
            batch_input_padded, pad = pad_dataproto_to_divisor(batch_input, wg.world_size)
            batch_output = wg.generate_sequences(batch_input_padded)
            batch_output = unpad_dataproto(batch_output, pad)
        """
        sampling_params = _build_sampling_params(self.config, meta_info=getattr(batch, "meta_info", None))
        batch_prompt_ids = [list(ids) for ids in batch.non_tensor_batch["raw_prompt_ids"]]

        loop = get_event_loop()
        token_outputs = loop.run_until_complete(
            self._generate_batch_async(batch_prompt_ids, sampling_params)
        )
        # TODO[E-3.1]: TokenOutput -> DataProto 组装（与旧 generate_sequences 输出字段对齐）
        return self._token_outputs_to_dataproto(batch, token_outputs)

    def _token_outputs_to_dataproto(self, batch: DataProto, token_outputs) -> DataProto:
        """把 List[TokenOutput] 组装成旧 generate_sequences 的输出字段（已实现）。

        委托给模块级 assemble_step_dataproto（纯函数，可脱离 Ray/worker 单测）。
        prompt 左填充 / response 右填充 / position_ids 由 mask 推。
        """
        rc = self.config.actor_rollout_ref.rollout
        return assemble_step_dataproto(
            prompt_ids_list=[list(ids) for ids in batch.non_tensor_batch["raw_prompt_ids"]],
            token_outputs=token_outputs,
            uids=list(batch.non_tensor_batch["uid"]),
            traj_uids=list(batch.non_tensor_batch.get("traj_uid", batch.non_tensor_batch["uid"])),
            data_sources=list(batch.non_tensor_batch.get(
                "data_source", ["unknown"] * len(token_outputs))),
            pad_id=self.tokenizer.pad_token_id,
            max_prompt_len=rc.prompt_length,
            max_resp_len=rc.response_length,
        )


# 注：vanilla_multi_turn_loop / dynamic_multi_turn_loop 本身保持同步结构不变，
# 仅把内部 `actor_rollout_wg.generate_sequences(...)` 调用替换为 `self.generate_step(batch)`。
# 即重写面集中在「生成那一行」，env.step/reset、gather_rollout_data、filter_group_data 不动。
