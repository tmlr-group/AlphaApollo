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

"""Learning-owned multi-turn rollout collection for the pinned verl runtime."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import numpy as np
import torch
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
from verl import DataProto
from verl.models.transformers.qwen2_vl import get_rope_index
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
from verl.utils.ray_utils import get_event_loop

from alphaapollo.learning.adapters import RolloutDataProtoAdapter
from alphaapollo.learning.on_policy.rollout.reasoning_consumer import (
    LearningTrajectoryBatch,
    ReasoningRolloutConsumer,
)
from alphaapollo.learning.on_policy.rollout.utils import (
    filter_group_data,
    process_image,
    to_list_of_dict,
    torch_to_numpy,
)
from alphaapollo.learning.rollout_contract import RolloutBatch
from alphaapollo.common.environment.provider import EnvironmentProvider


def _trajectory_success_metrics(
    trajectories: LearningTrajectoryBatch,
) -> dict[str, np.ndarray]:
    """Aggregate task outcomes from canonical trajectory transitions."""

    metrics: dict[str, list[float]] = {"success_rate": []}
    for trajectory in trajectories.trajectories:
        terminal = trajectory.turns[-1] if trajectory.turns else None
        won = float(bool(terminal and terminal.terminal_success))
        metrics["success_rate"].append(won)
        if terminal is None:
            continue
        metadata = terminal.environment_metadata
        if trajectory.data_source == "webshop":
            metrics.setdefault("webshop/task_score", []).append(
                float(metadata.get("task_score", 0.0))
            )
        elif trajectory.data_source == "search":
            source = str(metadata.get("data_source", "search"))
            metrics.setdefault(f"{source}_success_rate", []).append(won)
        elif trajectory.data_source == "alfworld":
            gamefile = str(metadata.get("extra.gamefile") or "")
            for task_type in (
                "pick_and_place",
                "pick_two_obj_and_place",
                "look_at_obj_in_light",
                "pick_heat_then_place_in_recep",
                "pick_cool_then_place_in_recep",
                "pick_clean_then_place_in_recep",
            ):
                if task_type in gamefile:
                    metrics.setdefault(f"alfworld/{task_type}_success_rate", []).append(
                        won
                    )
                    break
    return {
        key: np.asarray(values, dtype=np.float32) for key, values in metrics.items()
    }


def _attach_action_validity_signals(batch, infos, batch_size: int) -> None:
    """Preserve split validity signals while keeping the legacy combined flag."""

    if len(infos) != batch_size:
        raise ValueError(
            f"Expected {batch_size} environment infos, received {len(infos)}"
        )

    detail_keys = ("is_response_format_valid", "is_env_action_valid")
    for key in detail_keys:
        if all(key in info for info in infos):
            batch.non_tensor_batch[key] = np.asarray(
                [info[key] for info in infos], dtype=bool
            )

    if all("is_action_valid" in info for info in infos):
        combined = np.asarray([info["is_action_valid"] for info in infos], dtype=bool)
    elif all(key in batch.non_tensor_batch for key in detail_keys):
        combined = np.logical_and(
            batch.non_tensor_batch["is_response_format_valid"],
            batch.non_tensor_batch["is_env_action_valid"],
        )
    else:
        combined = np.ones(batch_size, dtype=bool)
    batch.non_tensor_batch["is_action_valid"] = combined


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
    p = prompt_ids[-max_prompt_len:]  # 超长截左（保留最近 obs）
    r = response_ids[:max_resp_len]  # 超长截右
    lp = (log_probs or [0.0] * len(response_ids))[:max_resp_len]

    n_lpad, n_rpad = max_prompt_len - len(p), max_resp_len - len(r)
    prompts = [pad_id] * n_lpad + p  # 左填充
    responses = r + [pad_id] * n_rpad  # 右填充
    rollout_log_probs = lp + [0.0] * (max_resp_len - len(lp))
    input_ids = prompts + responses
    attention_mask = [0] * n_lpad + [1] * len(p) + [1] * len(r) + [0] * n_rpad

    am = torch.tensor(attention_mask, dtype=torch.long)
    position_ids = torch.clamp(am.cumsum(dim=-1) - 1, min=0)  # 左填充安全的 position id
    return {
        "prompts": torch.tensor(prompts, dtype=torch.long),
        "responses": torch.tensor(responses, dtype=torch.long),
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": am,
        "position_ids": position_ids,
        "rollout_log_probs": torch.tensor(rollout_log_probs, dtype=torch.float),
        "rm_scores": torch.zeros(
            max_resp_len, dtype=torch.float
        ),  # slot only; the reward manager fills values
    }


def assemble_step_dataproto(
    prompt_ids_list: list[list[int]],
    token_outputs: list,  # list[TokenOutput]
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
            list(pids),
            list(out.token_ids),
            out.log_probs,
            pad_id=pad_id,
            max_prompt_len=max_prompt_len,
            max_resp_len=max_resp_len,
        )
        row.update(uid=uid, traj_uid=tuid, data_source=ds)  # non_tensor
        rows.append(row)
    return DataProto.from_single_dict(collate_fn(rows))


def _build_sampling_params(
    config, meta_info=None, validate: bool = False
) -> dict[str, Any]:
    """Build pinned-verl sampling parameters from rollout config and batch metadata."""
    rc = config.actor_rollout_ref.rollout
    meta_info = meta_info or {}
    do_sample = meta_info.get("do_sample", True)
    validate = validate or meta_info.get("validate", False)

    params: dict[str, Any] = {
        "logprobs": True,  # 灰色区 O: keeps TokenOutput.log_probs → rollout_log_probs
        "max_new_tokens": rc.response_length,
        "n": 1,  # GRPO via env.rollout.n; verl rollout.n MUST be 1
    }
    if not do_sample:  # greedy override (fork: do_sample=False branch)
        params.update(temperature=0.0, top_p=1.0, top_k=-1)
    elif validate:  # validate branch: val_kwargs.* (SamplingConfig has no rep_pen/seed)
        vk = rc.val_kwargs
        params.update(
            temperature=vk.temperature,
            top_p=getattr(vk, "top_p", 1.0),
            top_k=getattr(vk, "top_k", -1),
        )
    else:  # train branch: full rollout.* parity
        params.update(
            temperature=rc.temperature,
            top_p=getattr(rc, "top_p", 1.0),
            top_k=getattr(rc, "top_k", -1),
            repetition_penalty=getattr(rc, "repetition_penalty", 1.0),
        )
        seed = getattr(
            rc, "seed", None
        )  # fork: config.get("seed", 0); only set if present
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

    async def _generate_batch_async(
        self, batch_prompt_ids: list[list[int]], sampling_params
    ):
        """整步批量并发生成（async per-turn generation via LLMServerClient）。"""
        tasks = [self._generate_one(pids, sampling_params) for pids in batch_prompt_ids]
        return await asyncio.gather(*tasks)  # List[TokenOutput]

    def generate_step(self, batch: DataProto, validate: bool = False) -> DataProto:
        """同步入口（从同步 multi_turn_loop 调用），内部跑异步并发。

        Reads raw_prompt_ids from non_tensor_batch, drives async LLMServerClient.
        读取 batch.non_tensor_batch["raw_prompt_ids"] 并发调 LLMServerClient.generate。
        """
        return self._generate_step_uncaptured(batch, validate=validate)

    def _generate_step_uncaptured(
        self, batch: DataProto, *, validate: bool
    ) -> DataProto:
        sampling_params = _build_sampling_params(
            self.config,
            meta_info=getattr(batch, "meta_info", None),
            validate=validate,
        )
        batch_prompt_ids = [
            list(ids) for ids in batch.non_tensor_batch["raw_prompt_ids"]
        ]

        loop = get_event_loop()
        token_outputs = loop.run_until_complete(
            self._generate_batch_async(batch_prompt_ids, sampling_params)
        )
        return self._token_outputs_to_dataproto(batch, token_outputs)

    def _token_outputs_to_dataproto(self, batch: DataProto, token_outputs) -> DataProto:
        """把 List[TokenOutput] 组装成旧 generate_sequences 的输出字段（已实现）。

        委托给模块级 assemble_step_dataproto（纯函数，可脱离 Ray/worker 单测）。
        prompt 左填充 / response 右填充 / position_ids 由 mask 推。
        """
        rc = self.config.actor_rollout_ref.rollout
        return assemble_step_dataproto(
            prompt_ids_list=[
                list(ids) for ids in batch.non_tensor_batch["raw_prompt_ids"]
            ],
            token_outputs=token_outputs,
            uids=list(batch.non_tensor_batch["uid"]),
            traj_uids=list(
                batch.non_tensor_batch.get("traj_uid", batch.non_tensor_batch["uid"])
            ),
            data_sources=list(
                batch.non_tensor_batch.get(
                    "data_source", ["unknown"] * len(token_outputs)
                )
            ),
            pad_id=self.tokenizer.pad_token_id,
            max_prompt_len=rc.prompt_length,
            max_resp_len=rc.response_length,
        )


class TrajectoryCollector(AsyncTrajectoryMixin):
    def __init__(
        self,
        config,
        tokenizer: PreTrainedTokenizer,
        processor=None,
    ):
        """
        Initialize the TrajectoryProcessor class.

        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.reasoning_consumer: ReasoningRolloutConsumer | None = None
        self.trajectory_postprocessor = None
        self._rollout_is_train = True

    def set_generation_backend(self, backend: Any) -> None:
        """Inject Learning's live rollout backend into the Reasoning producer."""

        self.reasoning_consumer = ReasoningRolloutConsumer(
            backend=backend,
            tokenizer=self.tokenizer,
            config=self.config,
        )

    def set_trajectory_postprocessor(self, postprocessor) -> None:
        """Set the one shared algorithm hook over Learning trajectory records."""

        self.trajectory_postprocessor = postprocessor

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: dict,
    ):
        """
        Process one text or image observation into a model-ready sample.

        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys

        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch["raw_prompt"][item]
        data_source = gen_batch.non_tensor_batch["data_source"][item]

        # Get observation components
        obs_texts = obs.get("text", None)
        obs_images = obs.get("image", None)
        obs_anchors = obs.get("anchor", None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = (
            torch_to_numpy(obs_anchor, is_object=True)
            if isinstance(obs_anchor, torch.Tensor)
            else obs_anchor
        )

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content:
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ""
        if obs_text is not None:
            obs_content += obs_text
        else:
            print("Warning: No text observation found!")

        chat = np.array(
            [
                {
                    "content": obs_content,
                    "role": "user",
                }
            ]
        )

        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False
        )

        # Initialize return dict
        row_dict = {}

        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace(
                "<image>", "<|vision_start|><|image_pad|><|vision_end|>"
            )
            row_dict["multi_modal_data"] = {"image": [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(
                row_dict["multi_modal_data"]["image"], return_tensors="pt"
            )
            image_grid_thw = image_inputs["image_grid_thw"]
            row_dict["multi_modal_inputs"] = {
                key: val for key, val in image_inputs.items()
            }
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while "<image>" in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        "<image>",
                        "<|vision_start|>"
                        + "<|placeholder|>"
                        * (image_grid_thw[index].prod() // merge_length)
                        + "<|vision_end|>",
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace(
                    "<|placeholder|>", self.processor.image_token
                )

        else:
            raw_prompt = prompt_with_chat_template

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.config.data.truncation,
        )
        if is_multi_modal:
            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = (
                    raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
                )
            elif self.config.data.truncation == "error":
                maximum = self.config.data.max_prompt_length
                raise RuntimeError(
                    f"Prompt length {len(raw_prompt_ids)} exceeds maximum {maximum}."
                )

        # Build final output dict
        row_dict.update(
            {
                "input_ids": input_ids[0],
                "attention_mask": attention_mask[0],
                "position_ids": position_ids[0],
                "raw_prompt_ids": raw_prompt_ids,
                "anchor_obs": _obs_anchor,
                "index": item,
                "data_source": data_source,
            }
        )

        if self.config.data.get("return_raw_chat", False):
            row_dict["raw_prompt"] = chat.tolist()

        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto,
        obs: dict,
    ) -> DataProto:
        """
        Convert a batch of environment observations into model-ready samples.

        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Observation without appended history.

        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        # verl 0.9 no longer tokenizes input_ids into the dataset batch (raw_prompt +
        # dummy_tensor only); size from the batch itself. per-sample prompts are built
        # from non_tensor raw_prompt + obs in preprocess_single_sample below.
        batch_size = len(gen_batch.batch)
        processed_samples = []

        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)

        # Aggregate batch data
        batch = collate_fn(processed_samples)

        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch, meta_info=gen_batch.meta_info
        )

        return new_batch

    def gather_rollout_data(
        self,
        total_batch_list: list[list[dict]],
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        success: dict[str, np.ndarray],
        traj_uid: np.ndarray,
        tool_callings: np.ndarray,
        meta_info: dict[str, Any] | None = None,
    ) -> DataProto:
        """
        Collect per-step rows into the DataProto consumed by the trainer.

        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)
        trajectory_success = np.asarray(success["success_rate"]).reshape(-1)
        if len(trajectory_success) != batch_size:
            raise ValueError(
                "Per-trajectory success count does not match rollout batch size: "
                f"{len(trajectory_success)} != {batch_size}"
            )

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)

        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data["traj_uid"], (
                    "data is not from the same trajectory"
                )
                if data["active_masks"]:
                    # episode_rewards
                    data["episode_rewards"] = episode_rewards[bs]
                    data["episode_reward"] = episode_rewards[bs]
                    # episode_lengths
                    data["episode_lengths"] = episode_lengths[bs]
                    data["episode_length"] = episode_lengths[bs]

                    # Bake the real episode reward into the kept rm_scores slot at the
                    # last valid response token, mirroring EpisodeRewardManager attribution
                    # (episode.py). episode_rewards/episode_lengths are np scalars here;
                    # rm_scores is the per-row [max_resp_len] float tensor from
                    # _assemble_one_row (currently zeros). EpisodeRewardManager short-circuits
                    # on rm_scores presence and returns THIS real value instead of zeros.
                    normalize_by_length = self.config.get("alphaapollo", {}).get(
                        "normalize_by_length", False
                    )
                    prompt_length = data["prompts"].shape[-1]
                    valid_response_length = int(
                        data["attention_mask"][prompt_length:].sum()
                    )
                    if normalize_by_length:
                        # Guard against a zero episode length (mirrors episode.py):
                        # avoids a ZeroDivisionError in the degenerate empty-episode
                        # case; fall back to the unnormalized reward.
                        _ep_len = float(episode_lengths[bs])
                        score = (
                            float(episode_rewards[bs]) / _ep_len
                            if _ep_len > 0
                            else float(episode_rewards[bs])
                        )
                    else:
                        score = float(episode_rewards[bs])
                    if "rm_scores" not in data:
                        data["rm_scores"] = torch.zeros_like(
                            data["responses"], dtype=torch.float
                        )
                    if valid_response_length > 0:
                        data["rm_scores"][valid_response_length - 1] = score
                    # With no valid response token, the row remains all-zero.

                    # tool_callings
                    data["tool_callings"] = tool_callings[bs]
                    # Preserve the terminal task outcome for this trajectory.
                    # ``success_rate`` below remains the batch aggregate for logging.
                    data["is_success_terminal"] = trajectory_success[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)

        # NOTE: state saver
        # Convert trajectory data to DataProto format
        collated = collate_fn(effective_batch)
        rollout = RolloutBatch.from_collated(collated, meta_info=meta_info)
        return RolloutDataProtoAdapter(dataproto_class=DataProto).convert(rollout)

    def vanilla_multi_turn_loop(
        self,
        gen_batch: DataProto,
        envs: EnvironmentProvider,
        actor_rollout_wg=None,
        group_size: int = 1,
    ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Actor worker group (compatibility argument).
            envs (EnvironmentProvider): Common per-episode Environment provider.

        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """

        if self.reasoning_consumer is None:
            raise RuntimeError("Reasoning GenerationBackend was not injected")
        return self._reasoning_multi_turn_loop(
            gen_batch=gen_batch,
            envs=envs,
            group_size=group_size,
        )

        # TEMPORARY(#201): retained only for isolated collector tests and a
        # controlled rollback while the Reasoning path is deployed. Production
        # trainer initialization always injects a GenerationBackend.
        batch_size = len(gen_batch.batch)

        # Initial observations from the environment.
        # Read env_kwargs non-destructively (.get, not .pop). The dynamic-sampling (DAPO)
        # path re-invokes this loop with the SAME gen_batch on each resample retry;
        # a destructive .pop() would consume env_kwargs on the first rollout and yield
        # None on every retry (envs.reset(kwargs=None) -> TypeError in env.reset).
        # .get() is parity-safe: gen_batch is never unioned into the training batch
        # (trainer.py replaces batch with the rollout output), preprocess_batch builds
        # a fresh batch, and algorithm hooks can inspect env_kwargs before this call.
        obs, infos = envs.reset(
            kwargs=gen_batch.non_tensor_batch.get("env_kwargs", None)
        )

        lenght_obs = len(obs["text"]) if obs["text"] is not None else len(obs["image"])
        assert len(gen_batch.batch) == lenght_obs, (
            f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        )

        if group_size > 1:
            uid_batch = []
            for i in range(batch_size):
                if i % group_size == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else:
            uid_batch = np.array(
                [str(uuid.uuid4()) for _ in range(len(gen_batch.batch))], dtype=object
            )
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array(
            [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
        )
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            # TODO: modify the active_mask to threshold the rollout based on the top-reward index.
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)

            # uid/traj_uid/data_source must be on batch BEFORE generate_step reads them
            batch.non_tensor_batch["uid"] = uid_batch
            batch.non_tensor_batch["traj_uid"] = traj_uid
            # raw_prompt_ids stays in non_tensor_batch (not popped) so generate_step can read it
            batch_input = batch  # raw_prompt_ids/uid/traj_uid/data_source stay in non_tensor_batch
            batch_input.meta_info = gen_batch.meta_info

            # Replace pad→generate_sequences→unpad with a single async LLMServerClient call
            batch_output = self.generate_step(batch_input)

            # generate_step (assemble_step_dataproto) rebuilds the canonical left-padded
            # prompt tensors, so they overlap the pre-generation copies preprocess_batch
            # produced. verl 0.9 union asserts overlapping keys are equal, so drop the
            # pre-generation copies and let the generation output win (this is the
            # pad→generate_sequences→unpad replacement — the generation output is canonical).
            for _k in ("input_ids", "attention_mask", "position_ids"):
                if _k in batch.batch.keys():
                    batch.batch.pop(_k)
            batch = batch.union(batch_output)

            text_actions = self.tokenizer.batch_decode(
                batch.batch["responses"], skip_special_tokens=True
            )

            next_obs, rewards, dones, infos = envs.step(text_actions)

            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            _attach_action_validity_signals(batch, infos, batch_size)

            tool_calling_values = []
            for info in infos:
                tool_calling = False
                if "tool_calling" in info:
                    tool_calling = bool(info["tool_calling"])
                elif "tool_infos" in info:
                    tool_infos = info["tool_infos"]
                    if isinstance(tool_infos, dict):
                        tool_calling = bool(tool_infos.get("tool_calling", False))
                    elif isinstance(tool_infos, list) and len(tool_infos) > 0:
                        # Check if any tool_info has tool_calling=True
                        tool_calling = any(
                            tool_info.get("tool_calling", False)
                            if isinstance(tool_info, dict)
                            else False
                            for tool_info in tool_infos
                        )
                tool_calling_values.append(1.0 if tool_calling else 0.0)

            tool_callings[active_masks] += np.array(
                tool_calling_values, dtype=np.float32
            )[active_masks]
            # Create reward tensor, only assign rewards for active environments
            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, (
                "env must return one reward per environment; "
                f"got {len(rewards)} rewards for {batch_size} environments"
            )
            batch.non_tensor_batch["rewards"] = torch_to_numpy(rewards, is_object=True)
            # TEMPORARY(#174): the Learning-owned collector remains the rollout producer
            # until Reasoning exposes the generic concurrent runner. Keep the explicit
            # canonical names here so the future producer can replace this loop directly.
            batch.non_tensor_batch["raw_env_reward"] = torch_to_numpy(
                rewards, is_object=True
            )
            batch.non_tensor_batch["done"] = torch_to_numpy(dones, is_object=True)
            batch.non_tensor_batch["active_masks"] = torch_to_numpy(
                active_masks, is_object=True
            )

            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)

            # Update observations for next step
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break

        success: dict[str, np.ndarray] = envs.success_evaluator(
            total_infos=total_infos,
            total_batch_list=total_batch_list,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
        )

        print(f"success: {success}")

        return (
            total_batch_list,
            episode_rewards,
            episode_lengths,
            success,
            traj_uid,
            tool_callings,
        )

    def _reasoning_multi_turn_loop(
        self,
        *,
        gen_batch: DataProto,
        envs: EnvironmentProvider,
        group_size: int,
    ):
        """Consume canonical Reasoning results without exposing them to algorithms."""

        assert self.reasoning_consumer is not None
        validate = bool(getattr(gen_batch, "meta_info", {}).get("validate", False))
        trajectories = self.reasoning_consumer.collect(
            gen_batch,
            envs,
            group_size=group_size,
            validate=validate,
        )
        if self.trajectory_postprocessor is not None:
            trajectories = self.trajectory_postprocessor(
                trajectories,
                is_train=self._rollout_is_train,
            )
            if not isinstance(trajectories, LearningTrajectoryBatch):
                raise TypeError(
                    "trajectory postprocessor must return LearningTrajectoryBatch"
                )
        total_batch_list = self.reasoning_consumer.to_step_rows(trajectories)
        episode_rewards = np.asarray(
            [
                sum(float(row["raw_env_reward"]) for row in rows)
                for rows in total_batch_list
            ],
            dtype=np.float32,
        )
        episode_lengths = np.asarray(
            [len(rows) for rows in total_batch_list], dtype=np.float32
        )
        tool_callings = np.asarray(
            [
                sum(float(row["tool_callings"]) for row in rows)
                for rows in total_batch_list
            ],
            dtype=np.float32,
        )
        success = _trajectory_success_metrics(trajectories)
        return (
            total_batch_list,
            episode_rewards,
            episode_lengths,
            success,
            np.asarray(
                [trajectory.trajectory_id for trajectory in trajectories.trajectories],
                dtype=object,
            ),
            tool_callings,
        )

    def dynamic_multi_turn_loop(
        self,
        gen_batch: DataProto,
        envs: EnvironmentProvider,
        actor_rollout_wg=None,
    ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met.
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentProvider): Common Environment provider.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        # Absent-safe read — filter_groups may be None when dynamic sampling is disabled.
        # This site is only reached when the multi_turn_loop guard has already confirmed
        # filter_groups is enabled; the defensive read here ensures no AttributeError if ever
        # reached unexpectedly with filter_groups=None.
        _fg = self.config.algorithm.get("filter_groups") or {}
        max_try_count = _fg.get("max_num_gen_batches")
        # Fail-fast on a clear, actionable error instead of an opaque
        # `TypeError: '<' not supported between 'int' and 'NoneType'` mid-rollout.
        # This branch is only reached when filter_groups.enable is True (the
        # multi_turn_loop guard), so max_num_gen_batches MUST be a positive int.
        if max_try_count is None or max_try_count <= 0:
            raise ValueError(
                "algorithm.filter_groups.enable=True requires "
                "algorithm.filter_groups.max_num_gen_batches to be a positive int "
                f"(the dynamic-sampling retry cap); got {max_try_count!r}"
            )

        target_size = self.config.data.train_batch_size * self.config.env.rollout.n
        while len(total_batch_list) < target_size and try_count < max_try_count:
            if len(total_batch_list) > 0:
                print(
                    f"valid trajectories={len(total_batch_list)}; target={target_size}; "
                    f"retry={try_count}/{max_try_count}"
                )
            try_count += 1

            (
                batch_list,
                episode_rewards,
                episode_lengths,
                success,
                traj_uid,
                tool_callings,
            ) = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                group_size=self.config.env.rollout.n,
            )
            (
                batch_list,
                episode_rewards,
                episode_lengths,
                success,
                traj_uid,
                tool_callings,
            ) = filter_group_data(
                batch_list=batch_list,
                episode_rewards=episode_rewards,
                episode_lengths=episode_lengths,
                success=success,
                traj_uid=traj_uid,
                tool_callings=tool_callings,
                config=self.config,
                last_try=(try_count == max_try_count),
            )

            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {
            key: np.concatenate([success[key] for success in total_success], axis=0)
            for key in total_success[0].keys()
        }
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return (
            total_batch_list,
            total_episode_rewards,
            total_episode_lengths,
            total_success,
            total_traj_uid,
            total_tool_callings,
        )

    def multi_turn_loop(
        self,
        gen_batch: DataProto,
        envs: EnvironmentProvider,
        actor_rollout_wg=None,
        is_train: bool = True,
    ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentProvider): Common Environment provider.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        group_size = max(int(self.config.env.rollout.n), 1)
        self._rollout_is_train = is_train
        if is_train and group_size > 1:
            gen_batch = gen_batch.repeat(repeat_times=group_size, interleave=True)

        # Initial observations from the environment
        # Absent-safe read — algorithm.filter_groups defaults to None in verl 0.9
        # AlgoConfig; treat None as disabled (enable=False) to avoid AttributeError on the
        # smoke path. Only enter the dynamic branch when filter_groups is present AND enabled.
        _fg = self.config.algorithm.get("filter_groups")
        if _fg is not None and _fg.get("enable", False) and is_train:
            if group_size <= 1:
                raise ValueError("dynamic group filtering requires env.rollout.n > 1")
            # Dynamic Sampling (for DAPO)
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
                totoal_tool_callings,
            ) = self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
                totoal_tool_callings,
            ) = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                group_size=group_size if is_train else 1,
            )

        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
            meta_info=gen_batch.meta_info,
        )

        return gen_batch_output
