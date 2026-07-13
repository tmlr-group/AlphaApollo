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

"""AlphaApollo CoDaPO algorithm utilities.

CoDaWeighting: a `@register_adv_est("codapo")` registered advantage estimator
that reproduces the v2 fork's `compute_codapo_advantage` math element-wise
(numeric parity, torch.allclose atol=1e-5).

Plumbing problem this module solves:
  - The math needs `old_log_probs` (the policy's confidence term), but verl's
    `compute_advantage` dispatch (ray_trainer.py:246-280) does NOT pass `batch`
    to non-GDPO estimators, and unpacks exactly 2 return values.
  - Resolution: the registered fn declares an optional `batch: dict` kwarg
    (mirroring the GDPO precedent at core_algos.py:361-371); the AlphaApollo
    trainer subclass injects `batch=data.batch` explicitly for `adv_estimator
    == "codapo"` (see `_compute_advantage_codapo` below + trainer.py dispatch
    override). The fn reads `batch["old_log_probs"]` and writes
    `batch["codapo_weights"] = weights` via dict-reference mutation — a
    side-channel that survives the 2-tuple registry contract.

Zero verl edits: registration is a decorator import side-effect
(`@register_adv_est("codapo")`); the dispatch wrapper lives entirely in this
extension layer and is invoked from the AlphaApollo trainer subclass only.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import register_adv_est

logger = logging.getLogger(__name__)


class DuplicateBatchDataLoader:
    """A dataloader wrapper that yields each batch twice, doubling the number of batches.

    Example: batches [1,2,3,4], [5,6,7,8] -> [1,2,3,4], [1,2,3,4], [5,6,7,8], [5,6,7,8]

    CoDaPO uses this so that each prompt batch is seen on two consecutive steps:
    an even "prepare" step (compute weights, select top-difficulty questions) followed by an
    odd "apply" step (reorganize the batch to focus on the selected questions).
    """

    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __len__(self):
        return len(self.dataloader) * 2

    def __iter__(self):
        for batch_dict in self.dataloader:
            yield batch_dict
            yield batch_dict

    def state_dict(self):
        return self.dataloader.state_dict()

    def load_state_dict(self, state_dict):
        return self.dataloader.load_state_dict(state_dict)


def reorganize_batch_for_odd_step(batch: DataProto, selected_keys: set, repeat_count: int) -> DataProto:
    """CoDaLearning odd-step reorganization — focuses the duplicated batch onto S.

    The matching key is `env_kwargs[i]["question"]` (question TEXT), not
    `raw_prompt_ids`. `raw_prompt_ids` is constructed FRESH per (trajectory,
    step) row inside `multi_turn_rollout/rollout_loop.py preprocess_batch` by
    tokenizing the env's CURRENT-STEP OBSERVATION TEXT — it is neither present
    pre-rollout nor stable across steps, so it cannot serve as a cross-step
    identity. `env_kwargs["question"]` IS present and un-popped at this call
    site (this helper runs in `trainer.py fit()` BEFORE `_get_env_gen_batch`;
    the `envs.reset()` pop happens later, inside `multi_turn_loop`), is a
    plain string from the dataset row, and is IDENTICAL across the two
    `DuplicateBatchDataLoader` yields of the same batch_dict (the loader
    yields the same object twice — no regeneration, unlike `uid`).

    The even-step recording (`trainer.py` top-K selection block) records
    `anchor_obs` (the post-rollout non-tensor field carrying the env's
    un-prompted/un-templated initial observation — `obs.copy()` at env reset,
    env_manager.py:96, == the raw question text for non-multimodal
    informal-math envs) as the question-text key for `self._codapo_next_keys`,
    so both sides of the even->odd handoff use the SAME string representation.

    FAIL-LOUD: raises KeyError (does NOT silently return the batch unchanged)
    when `env_kwargs` is absent — a silent skip would invisibly break the
    focused-subset-S requirement.

    Args:
        batch: the pre-rollout DataProto built from the duplicated batch_dict
            (i.e. `DataProto.from_single_dict(batch_dict)` with `uid` already
            (re)assigned — BEFORE `_get_env_gen_batch` pops keys for rollout;
            `env_kwargs` is still present and un-popped at this point).
        selected_keys: set of question-text strings (`anchor_obs` values)
            selected on the prior even step (`self._codapo_next_keys`).
        repeat_count: number of times to repeat each selected-question group
            (`alphaapollo.codapo.repeat_count`).

    Returns:
        A new DataProto whose rows are the matching entities repeated
        `repeat_count` times (looped until `original_batch_size` is reached),
        truncated to `original_batch_size`, with every batch tensor and
        non_tensor array/list indexed consistently by the same row selection.

    Raises:
        KeyError: if `env_kwargs` is absent from `batch.non_tensor_batch`.
    """
    if "env_kwargs" not in batch.non_tensor_batch:
        raise KeyError(
            "[CoDaPO] env_kwargs absent from batch.non_tensor_batch at odd step — "
            "cannot build focused subset S. env_kwargs (carrying the "
            "'question' text match key) must be present BEFORE "
            "_get_env_gen_batch / envs.reset() pop it (see rollout_loop.py)."
        )

    env_kwargs = batch.non_tensor_batch["env_kwargs"]
    original_batch_size = len(env_kwargs)

    # group matching row indices by their question-text key, preserving
    # first-seen (dict-insertion) order — mirrors v2's question_idx loop order.
    key_to_indices: dict = {}
    for entity_idx in range(original_batch_size):
        env_kwarg = env_kwargs[entity_idx]
        if not isinstance(env_kwarg, dict):
            continue
        key = env_kwarg.get("question")
        if key in selected_keys:
            key_to_indices.setdefault(key, []).append(entity_idx)

    matching_groups = list(key_to_indices.values())

    selected_entity_indices: list = []
    group_idx = 0
    while len(selected_entity_indices) < original_batch_size:
        if not matching_groups:
            break
        if group_idx >= len(matching_groups):
            group_idx = 0
        matching_indices = matching_groups[group_idx]
        for _ in range(repeat_count):
            if len(selected_entity_indices) < original_batch_size:
                selected_entity_indices.extend(matching_indices)
        group_idx += 1

    selected_entity_indices = selected_entity_indices[:original_batch_size]

    if not selected_entity_indices:
        logger.debug("[CoDaPO] odd-step reorganization found no matching entities — batch unchanged")
        return batch

    idxs = torch.tensor(selected_entity_indices, dtype=torch.long)
    for key in list(batch.batch.keys()):
        if isinstance(batch.batch[key], torch.Tensor):
            batch.batch[key] = batch.batch[key][idxs].clone()
    for key in list(batch.non_tensor_batch.keys()):
        value = batch.non_tensor_batch[key]
        if isinstance(value, np.ndarray):
            batch.non_tensor_batch[key] = value[selected_entity_indices]
        elif isinstance(value, list):
            batch.non_tensor_batch[key] = [value[idx] for idx in selected_entity_indices]

    logger.info("[CoDaPO] step reorganized %d entities", len(selected_entity_indices))

    return batch


def _compute_codapo_core(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    log_probs: torch.Tensor,
    index: np.ndarray,
    outcome_scores: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    weight_offset: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CoDaPO advantage core math.

    Variable names and operation order are preserved exactly — do NOT
    refactor or rename; any deviation risks breaking element-wise numeric
    parity with the reference algorithm.

    The `outcome_scores` argument decouples the difficulty signal from the
    advantage/policy-gradient reward: `scores` (the per-row sum of
    `token_level_rewards`) keeps shaping the normalized advantage exactly as
    before, including any reward-shaping terms such as the invalid-action
    penalty. `id2accuracy`, however, is derived from `outcome_scores` — the
    unshaped 1.0/0.0 outcome reward — so a penalty applied to the advantage
    side does not also collapse the difficulty/confidence reweighting. When
    `outcome_scores` is omitted, accuracy falls back to `scores` (prior
    behavior, preserved for backward compatibility).

    Returns:
        (advantages, returns, weights) — 3-tuple. The registered wrapper
        below strips this to the 2-tuple registry contract and writes
        `weights` into the batch dict via the side-channel.
    """
    scores = token_level_rewards.sum(dim=-1)

    if outcome_scores is not None:
        acc_scores = outcome_scores.to(device=scores.device, dtype=scores.dtype)
    else:
        acc_scores = scores

    id2score = defaultdict(list)
    id2acc_score = defaultdict(list)
    id2mean = {}
    id2std = {}
    id2accuracy = {}
    response_avg_log_probs = {}  # average valid-token log_prob per response
    prompt_avg_log_probs = {}  # average response log_prob per prompt group

    with torch.no_grad():
        bsz = scores.shape[0]

        for i in range(bsz):
            masked_log_probs = log_probs[i] * response_mask[i]
            valid_token_count = response_mask[i].sum().item()
            if valid_token_count > 0:
                response_avg_log_probs[i] = masked_log_probs.sum().item() / valid_token_count
            else:
                response_avg_log_probs[i] = 0.0

        for i in range(bsz):
            id2score[index[i]].append(scores[i])
            id2acc_score[index[i]].append(acc_scores[i])

        id2response_indices = defaultdict(list)
        for i in range(bsz):
            id2response_indices[index[i]].append(i)

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
                acc_val = id2acc_score[idx][0].item()
                id2accuracy[idx] = 1.0 if acc_val == 1.0 else 0.0
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
                acc_tensor = torch.stack(id2acc_score[idx])
                correct_count = (acc_tensor == 1.0).sum().item()
                total_count = len(id2acc_score[idx])
                id2accuracy[idx] = correct_count / total_count
            else:
                raise ValueError(f"no score in prompt index: {idx}")

            response_log_probs_list = [response_avg_log_probs[i] for i in id2response_indices[idx]]
            if len(response_log_probs_list) > 0:
                prompt_avg_log_probs[idx] = sum(response_log_probs_list) / len(response_log_probs_list)
            else:
                prompt_avg_log_probs[idx] = 0.0

        weights = torch.zeros(bsz, device=scores.device, dtype=scores.dtype)

        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]

            # CoDaPO weighting: U-shaped difficulty (d) * confidence (c)
            acc = id2accuracy[index[i]]
            d = 1 - acc
            d_weight = 1 - 4 * (d - 0.5) ** 2

            prompt_log_prob = prompt_avg_log_probs[index[i]]
            c = torch.exp(torch.tensor(prompt_log_prob)).item()
            c_weight = c

            weight = c_weight * d_weight + weight_offset
            weights[i] = weight
            scores[i] = scores[i] * weight

        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores, weights


@register_adv_est("codapo")
def compute_codapo_advantage_v3(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    config=None,
    batch: Optional[dict] = None,
    outcome_scores: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    weight_offset: float = 0.1,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CoDaWeighting — registered `codapo` advantage estimator.

    Mirrors the GDPO batch-injection precedent (core_algos.py:361-371): declares
    an optional `batch: dict` kwarg that the AlphaApollo trainer subclass injects
    explicitly (verl's native `compute_advantage` dispatch does not pass `batch`
    for non-GDPO estimators — see `_compute_advantage_codapo` below).

    `weight_offset` resolution: CoDaPO knobs live under `alphaapollo.codapo.*`,
    NOT under `algorithm.codapo.*` — verl's `AlgoConfig` is a frozen structured
    dataclass with no `codapo` field, so putting them under `algorithm.*` raises
    `ConfigKeyError`. The dispatch wrapper passes `weight_offset` explicitly from
    `alphaapollo.codapo.*`; this fn's `weight_offset=0.1` default only applies
    when called directly (e.g. in tests) without that plumbing.

    `outcome_scores` (optional) is the per-row unshaped outcome reward
    (1.0/0.0), forwarded to `_compute_codapo_core` so the difficulty/confidence
    weighting is decoupled from any reward shaping (e.g. the invalid-action
    penalty) applied to `token_level_rewards`. When omitted, accuracy falls
    back to `token_level_rewards.sum(-1)` (prior behavior).

    Returns:
        (advantages, returns) — 2-tuple registry contract (NEVER 3-tuple; verl's
        dispatch unpacks exactly 2 values, ray_trainer.py:277). The 3rd return
        value (`weights`) is written into `batch["codapo_weights"]` via
        dict-reference mutation (a side-channel) so the trainer's even/odd
        CoDaSampling/CoDaLearning phases can read it back.
    """
    assert batch is not None, "codapo estimator requires batch dict injection (see trainer dispatch)"
    log_probs = batch["old_log_probs"]

    advantages, returns, weights = _compute_codapo_core(
        token_level_rewards,
        response_mask,
        log_probs,
        index,
        outcome_scores,
        epsilon,
        norm_adv_by_std_in_grpo,
        weight_offset,
    )

    batch["codapo_weights"] = weights  # dict-reference side-channel write (read by the trainer)

    return advantages, returns


def top_k_codapo_questions(weights: torch.Tensor, index, percentile: float) -> list:
    """CoDaSampling top-K selection.

    The defaultdict aggregation, group-invariant assert, `torch.quantile` call,
    and `>=` tie rule are preserved exactly — do NOT refactor, sort, or reorder;
    any deviation risks breaking selection-set parity. Iteration order follows
    dict-insertion order (uid first-seen order) — do NOT sort `top_uids`.

    Args:
        weights: per-entity CoDaPO weights (`batch["codapo_weights"]`), 1-D tensor.
        index: per-entity question uid array (`batch.non_tensor_batch["uid"]`).
        percentile: quantile cutoff in (0, 1) — keep the top `(1 - percentile)`
            fraction of questions by average CoDaPO weight.

    Returns:
        `top_uids` — list of uids whose average weight is `>= weight_threshold`
        (the `percentile`-quantile of per-question average weights), in
        dict-insertion order (NOT sorted by weight).
    """
    uid2weights = defaultdict(list)
    for entity_idx in range(len(weights)):
        uid2weights[index[entity_idx]].append(weights[entity_idx].item())

    uid2avg_weight = {}
    for uid, weights_list in uid2weights.items():
        weights_tensor = torch.tensor(weights_list)
        assert torch.allclose(weights_tensor, weights_tensor[0]), (
            f"CoDaWeighting group invariant violated for uid {uid}: {weights_list}"
        )
        uid2avg_weight[uid] = weights_list[0]

    question_weights = torch.tensor(list(uid2avg_weight.values()))
    weight_threshold = torch.quantile(question_weights, percentile).item()
    top_uids = [uid for uid, w in uid2avg_weight.items() if w >= weight_threshold]

    logger.debug("CoDaSampling: selected %d questions (percentile=%.2f)", len(top_uids), percentile)

    return top_uids


def select_codapo_top_questions(weights: torch.Tensor, index, percentile: float) -> list:
    """``top_k_codapo_questions`` with pad sentinel rows excluded.

    Pad rows (uid starting with ``__pad_``) are singleton GRPO groups whose
    ``codapo_weights`` are copied from real rows by ``pad_dataproto_to_divisor``.
    Passed into ``torch.quantile`` they each contribute a real-valued entry and
    shift the difficulty threshold, inflating the selected set — the fork selects
    over real prompts only. Filter to real rows (keeping weight↔uid alignment),
    then delegate. With no pad rows present this is a no-op pass-through.

    Args:
        weights: per-entity CoDaPO weights (``batch["codapo_weights"]``), 1-D tensor.
        index: per-entity question uid array (``batch.non_tensor_batch["uid"]``).
        percentile: quantile cutoff in (0, 1), forwarded unchanged.

    Returns:
        ``top_uids`` from ``top_k_codapo_questions`` over the real rows only.
    """
    real_idx = [i for i, u in enumerate(index) if not str(u).startswith("__pad_")]
    if len(real_idx) < len(index):
        sel = torch.tensor(real_idx, device=weights.device)
        weights = weights.index_select(0, sel)
        index = [index[i] for i in real_idx]
    return top_k_codapo_questions(weights, index, percentile)


def validate_codapo_config(percentile: float, repeat_count: int) -> None:
    """Validate CoDaPO config knobs and emit a sanity-check warning.

    Fail-fast on degenerate config: percentile in {0, 1} would zero-divide /
    degenerate-select; repeat_count < 1 is a non-positive resample factor.

    Args:
        percentile: top-K cutoff; must be in the open interval (0, 1).
        repeat_count: rollout repeats per selected question; must be >= 1.

    Raises:
        ValueError: if `percentile` is not in (0, 1) or `repeat_count` < 1.
    """
    if not (0.0 < percentile < 1.0):
        raise ValueError(f"algorithm.codapo.percentile must be in (0, 1), got {percentile}")
    if repeat_count < 1:
        raise ValueError(f"algorithm.codapo.repeat_count must be >= 1, got {repeat_count}")

    _recommended = 1.0 / (1.0 - percentile)
    if abs(repeat_count - _recommended) > 0.5:
        logger.warning(
            "[CoDaPO][WARNING] repeat_count=%s deviates from the recommended "
            "1/(1-percentile)=%.2f (percentile=%s). The refocused batch will not "
            "tile train_batch_size evenly; selected questions will be over-sampled "
            "unevenly. Consider repeat_count=%d.",
            repeat_count,
            _recommended,
            percentile,
            round(_recommended),
        )


def _compute_advantage_codapo(data, algo_config, alphaapollo_codapo_cfg):
    """Dispatch wrapper — injects `batch=data.batch` for the codapo estimator.

    Mirrors verl's else-branch dispatch shape (ray_trainer.py:246-277) so the
    non-codapo path in the trainer subclass stays byte-identical, while adding
    the one extra kwarg (`batch`) verl's native dispatch withholds for non-GDPO
    estimators. Zero verl edits — this wrapper lives entirely in the extension
    layer and is called only when `adv_estimator == "codapo"`.

    Args:
        data: the `DataProto` batch (mutated in place: `advantages`/`returns`
            tensors are written into `data.batch`; `codapo_weights` is written
            as a side effect of the registered fn via `data.batch` reference).
        algo_config: `self.config.algorithm` (verl-native `AlgoConfig`).
        alphaapollo_codapo_cfg: `alphaapollo.codapo.*` sub-config — CoDaPO knobs
            live here, NOT in `algo_config` (see compute_codapo_advantage_v3
            for the namespace rationale).

    Returns:
        `data`, with `data.batch["advantages"]` / `data.batch["returns"]` set.
    """
    from verl.trainer.ppo import core_algos

    adv_fn = core_algos.get_adv_estimator_fn("codapo")
    adv_kwargs = {
        "token_level_rewards": data.batch["token_level_rewards"],
        "response_mask": data.batch["response_mask"],
        "config": algo_config,
        "batch": data.batch,  # injection — the zero-verl-edit seam
    }
    if "uid" in data.non_tensor_batch:
        adv_kwargs["index"] = data.non_tensor_batch["uid"]
    adv_kwargs["norm_adv_by_std_in_grpo"] = bool(algo_config.get("norm_adv_by_std_in_grpo", True))
    adv_kwargs["weight_offset"] = float(alphaapollo_codapo_cfg.get("weight_offset", 0.1))

    # The invalid-action penalty mutates token_level_scores (and thus
    # token_level_rewards) in place at the shared valid_response_length-1
    # slot, so token_level_rewards is a SHAPED reward by this point. The
    # CoDaPO difficulty signal must instead read the unshaped per-row outcome
    # (1.0/0.0) — episode_rewards is set per row in gather_rollout_data
    # before any penalty is applied and is never mutated by
    # apply_invalid_action_penalty, so it survives as the clean accuracy
    # source. Fall back to prior behavior (no outcome_scores) if absent.
    if "episode_rewards" in data.non_tensor_batch:
        outcome = np.asarray(data.non_tensor_batch["episode_rewards"], dtype=np.float32)
        adv_kwargs["outcome_scores"] = torch.tensor(
            outcome,
            dtype=data.batch["token_level_rewards"].dtype,
            device=data.batch["token_level_rewards"].device,
        )
    else:
        # On the codapo path episode_rewards is set per row in
        # gather_rollout_data; its absence means the CoDaPO difficulty signal
        # silently degrades to the SHAPED token_level_rewards. Warn loudly
        # rather than fail silently so a mis-wired rollout is visible.
        logger.warning(
            "codapo: 'episode_rewards' absent from non_tensor_batch — CoDaPO "
            "difficulty falls back to shaped token_level_rewards (outcome_scores "
            "unset). Expected gather_rollout_data to populate it on the codapo path."
        )

    advantages, returns = adv_fn(**adv_kwargs)
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns

    logger.debug(
        "codapo dispatch: weight_offset=%.4f, codapo_weights mean=%.4f",
        adv_kwargs["weight_offset"],
        data.batch["codapo_weights"].mean().item() if "codapo_weights" in data.batch.keys() else float("nan"),
    )

    return data
