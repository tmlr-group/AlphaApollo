"""灰色区 E 最小验证:TokenOutput→DataProto 组装 + sync→async 桥接(无 GPU)。

不能验的(诚实):真实 vLLM 生成的 token 正确性、分布式权重同步、TransferQueue —— 需 GPU。
能验的(本测试):
  1. `assemble_step_dataproto`:List[TokenOutput] → 合法「每step一行」DataProto,过 to_tensordict。
  2. prompt 左填充 / response 右填充 / attention_mask / position_ids 组装正确。
  3. 多步轨迹(K 次 generate,history 累积)→ K 个 step 行,共享 traj_uid → 即「每step一行」。
  4. `AsyncTrajectoryMixin.generate_step` 同步入口内部跑 asyncio 并发(auto_await 桥接路径)。

用真实 verl 0.9 `TokenOutput` 类 + Mock server client(返回伪 token),全程无网络无 GPU。

运行:  python tests/poc-scaffold/test_rollout_assembly.py
或:    pytest tests/poc-scaffold/test_rollout_assembly.py -q
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # 让 import rollout_async 命中本目录

from verl import DataProto                                              # noqa: E402
from verl.utils.dataset.rl_dataset import collate_fn                    # noqa: E402
from verl.workers.rollout.replica import TokenOutput                    # noqa: E402 真实类

from rollout_async import AsyncTrajectoryMixin, assemble_step_dataproto  # noqa: E402

PAD, P, R = 0, 8, 6   # pad_id, max_prompt_len, max_resp_len


# ----------------------------------------------------------------------------- mock server
class MockLLMServerClient:
    """伪 LLMServerClient:按 prompt 长度造确定性 response,签名对齐真实 generate。"""

    def __init__(self, resp_len_fn=lambda p: min(R, max(1, len(p) // 2))):
        self.calls = 0
        self.resp_len_fn = resp_len_fn

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs) -> TokenOutput:
        self.calls += 1
        n = self.resp_len_fn(prompt_ids)
        await asyncio.sleep(0)  # 真异步让出
        return TokenOutput(
            token_ids=[900 + i for i in range(n)],
            log_probs=[-0.1 * (i + 1) for i in range(n)],
            stop_reason="completed",
        )


def _mk_collector(client) -> AsyncTrajectoryMixin:
    """最小 TrajectoryCollector 替身:只装 Mixin 所需的 config/tokenizer/llm_client。"""
    c = AsyncTrajectoryMixin()
    rc = SimpleNamespace(temperature=1.0, top_p=1.0, top_k=-1,
                         prompt_length=P, response_length=R,
                         val_kwargs=SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1))
    c.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rc))
    c.tokenizer = SimpleNamespace(pad_token_id=PAD)
    c.llm_client = client
    return c


def _input_batch(prompt_ids_list, uids, traj_uids) -> DataProto:
    rows = [{"x": torch.zeros(1),  # 占位张量(from_single_dict 需至少能 split)
             "raw_prompt_ids": pids, "uid": u, "traj_uid": t, "data_source": "informal_math"}
            for pids, u, t in zip(prompt_ids_list, uids, traj_uids)]
    return DataProto.from_single_dict(collate_fn(rows))


# ----------------------------------------------------------------------------- 测试
def test_assemble_passes_format_gate():
    """组装出的 step 行 DataProto 过 to_tensordict + 字段齐全。"""
    prompts = [[1, 2, 3, 4], [5, 6], [7, 8, 9, 10, 11, 12]]
    outs = [TokenOutput(token_ids=[901, 902, 903], log_probs=[-0.1, -0.2, -0.3]),
            TokenOutput(token_ids=[901], log_probs=[-0.5]),
            TokenOutput(token_ids=[9] * R, log_probs=[-0.1] * R)]  # 触发 response 截断
    dp = assemble_step_dataproto(
        prompts, outs, uids=["a", "b", "c"], traj_uids=["a0", "b0", "c0"],
        data_sources=["m"] * 3, pad_id=PAD, max_prompt_len=P, max_resp_len=R)
    assert len(dp.batch) == 3
    for k in ("prompts", "responses", "input_ids", "attention_mask", "position_ids", "rollout_log_probs"):
        assert k in dp.batch, f"缺字段 {k}"
    assert dp.batch["input_ids"].shape == (3, P + R)
    dp.to_tensordict()                                  # ← format gate
    for v in dp.non_tensor_batch.values():
        assert v.shape == (3,)
    assert "rm_scores" in dp.batch, "assemble_step_dataproto must carry an rm_scores slot (ROADMAP Criterion 2)"
    assert dp.batch["rm_scores"].shape == dp.batch["responses"].shape


def test_padding_is_correct():
    """左填 prompt / 右填 response / mask / position_ids 数值正确。"""
    prompts = [[1, 2, 3]]                                # 真实 prompt 长 3
    outs = [TokenOutput(token_ids=[901, 902], log_probs=[-0.1, -0.2])]  # 真实 resp 长 2
    dp = assemble_step_dataproto(prompts, outs, uids=["a"], traj_uids=["a0"],
                                 data_sources=["m"], pad_id=PAD, max_prompt_len=P, max_resp_len=R)
    am = dp.batch["attention_mask"][0]
    assert am.sum().item() == 3 + 2                      # 只有真实 token 计入
    # prompt 左填:前 P-3 个是 pad(mask=0),response 右填:后 R-2 个是 pad
    assert am[: P - 3].sum() == 0 and am[P - 3 : P].sum() == 3
    assert am[P : P + 2].sum() == 2 and am[P + 2 :].sum() == 0
    # input_ids 拼接 = prompts ++ responses
    assert torch.equal(dp.batch["input_ids"][0], torch.cat([dp.batch["prompts"][0], dp.batch["responses"][0]]))
    # position_ids 在真实 token 上单调、pad 处被 clamp 到 0
    pos = dp.batch["position_ids"][0]
    assert pos[: P - 3].tolist() == [0] * (P - 3)
    assert pos[P - 3 : P + 2].tolist() == [0, 1, 2, 3, 4]


def test_multistep_trajectory_makes_step_rows():
    """模拟环境多轮:K 步,history 累积,每步一次 generate → K 个 step 行,共享 traj_uid。"""
    client = MockLLMServerClient()
    traj_uid, uid = "traj-0", "prompt-0"
    history = [1, 2, 3]                                  # 初始 obs token
    step_prompts, step_outs = [], []
    loop = asyncio.new_event_loop()
    for _step in range(4):                               # 4 个 env step
        out = loop.run_until_complete(client.generate(
            request_id="x", prompt_ids=history, sampling_params={}))
        step_prompts.append(list(history))
        step_outs.append(out)
        history = history + list(out.token_ids) + [42]   # += response + 伪 env obs token
    loop.close()

    dp = assemble_step_dataproto(
        step_prompts, step_outs, uids=[uid] * 4, traj_uids=[traj_uid] * 4,
        data_sources=["m"] * 4, pad_id=PAD, max_prompt_len=P, max_resp_len=R)
    assert len(dp.batch) == 4                            # 4 行 = 4 个 step（每step一行）
    assert list(dp.non_tensor_batch["traj_uid"]) == [traj_uid] * 4   # 同轨迹
    assert list(dp.non_tensor_batch["uid"]) == [uid] * 4            # GRPO 分组键一致
    dp.to_tensordict()                                  # 仍过 format gate
    assert client.calls == 4


def test_sync_generate_step_bridges_async():
    """同步 generate_step 内部跑 asyncio 并发(sync→async 桥接路径,无 await 泄漏)。"""
    client = MockLLMServerClient()
    collector = _mk_collector(client)
    batch = _input_batch([[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]], uids=["a", "b"], traj_uids=["a0", "b0"])
    out_dp = collector.generate_step(batch, validate=False)   # 同步调用,内部异步 gather
    assert len(out_dp.batch) == 2
    assert client.calls == 2
    out_dp.to_tensordict()


if __name__ == "__main__":
    test_assemble_passes_format_gate()
    print("[PASS] TokenOutput→DataProto 组装过 format gate,字段齐全")
    test_padding_is_correct()
    print("[PASS] prompt 左填 / response 右填 / mask / position_ids 数值正确")
    test_multistep_trajectory_makes_step_rows()
    print("[PASS] 多步轨迹 → 4 个 step 行,共享 traj_uid(每step一行成立)")
    test_sync_generate_step_bridges_async()
    print("[PASS] 同步 generate_step 内部异步并发(sync→async 桥接通)")
    print("\nE 接口替换的结构已验证:同步入口 + 异步 generate + TokenOutput→DataProto。")
    print("仍需 GPU 验:真实 vLLM token 正确性 / 权重同步 / 端到端。")
