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

"""CoDaPO trainer: base trainer + CoDaPO-specific fit() hook overrides.

The base ``AlphaApolloRayPPOTrainer.fit()`` is the parity-critical path and stays
single/unmodified — this subclass only overrides the three template hooks it exposes
(``__init__`` dataloader wrap, ``_before_rollout`` odd-step reorg, ``_compute_advantage``
CoDaPO advantage + even-step selection). Adding an algorithm never forks fit().

CoDaLearning even/odd dual-update recap: each raw batch is yielded twice by
``DuplicateBatchDataLoader`` and the step count is doubled to match. ``batch_idx`` is
the raw (post-duplication) yield counter; even index = "prepare" step (full B + top-K
selection), odd index = "apply" step (focused subset S + second policy update on the
SAME duplicated batch).
"""

from __future__ import annotations

from verl import DataProto

from alphaapollo.learning.on_policy.trainer import AlphaApolloRayPPOTrainer
from alphaapollo.learning.on_policy.algorithms.codapo.core import (
    DuplicateBatchDataLoader,
    reorganize_batch_for_odd_step,
    select_codapo_top_questions,
    validate_codapo_config,
    _compute_advantage_codapo,
)


class CoDaPOTrainer(AlphaApolloRayPPOTrainer):
    # ------------------------------------------------------------------ __init__
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # CoDaLearning even/odd dual-update: wrap train_dataloader so each batch is
        # yielded twice and double the step count to match. total_training_steps is
        # derived from len(train_dataloader) in the base __init__ (via RayPPOTrainer)
        # BEFORE this wrap runs; doubling the loader without doubling the step count
        # would make is_last_step fire at half the intended duplicated-batch count.
        # (Order is identical to the pre-refactor single __init__.)
        cf = self.config.get("alphaapollo", {}).get("codapo", {})
        validate_codapo_config(cf.get("percentile", 0.75), cf.get("repeat_count", 4))
        self.train_dataloader = DuplicateBatchDataLoader(self.train_dataloader)
        self.total_training_steps *= 2
        self._codapo_next_keys = None  # even->odd state: set of question-text keys

    # ------------------------------------------------------------ _before_rollout
    def _before_rollout(self, batch: DataProto, batch_idx: int) -> DataProto:
        """Odd-step reorganization: reorganize the PRE-rollout batch (built from the
        duplicated batch_dict) onto the focused subset S selected on the prior even
        step, BEFORE _get_env_gen_batch pops env_kwargs for rollout (the pop happens
        later, inside multi_turn_loop, so env_kwargs["question"] is still intact
        here). uid is regenerated every iteration (it differs across the two
        DuplicateBatchDataLoader yields), so matching uses the question-text string
        (env_kwargs["question"], mirrored against anchor_obs on the even-step
        recording side -- both are the env's raw question string).
        """
        is_even = (batch_idx % 2 == 0)
        if not is_even and self._codapo_next_keys:
            rc = int(self.config.alphaapollo.codapo.get("repeat_count", 4))
            batch = reorganize_batch_for_odd_step(batch, self._codapo_next_keys, rc)
        return batch

    # --------------------------------------------------------- _compute_advantage
    def _compute_advantage(self, batch: DataProto, batch_idx: int, metrics: dict) -> DataProto:
        """CoDaPO advantage + even-step top-K selection.

        CoDaPO needs `batch` itself for its advantage computation, which verl's native
        dispatch does not pass through for most estimators (see core.py). token_level_scores
        is mutated in place by the invalid-action penalty in the base fit() before this
        hook runs; CoDaPO's difficulty signal reads the unshaped episode_rewards instead,
        so it is unaffected by that in-place mutation (see core.py).
        """
        aa_codapo = self.config.get("alphaapollo", {}).get("codapo", {})
        batch = _compute_advantage_codapo(batch, self.config.algorithm, aa_codapo)

        # CoDaLearning even-step top-K selection, run AFTER advantages/codapo_weights
        # are computed. Record selected rows' KEY as the env's raw question-text string
        # (`anchor_obs` -- env_manager.py sets "anchor": obs.copy() at env.reset(), the
        # question text for the non-multimodal informal-math env). This is the SAME
        # string as env_kwargs[i]["question"] matched on the odd-step side
        # (reorganize_batch_for_odd_step), so both sides of the even->odd handoff use
        # the question-text string consistently end-to-end.
        is_even = (batch_idx % 2 == 0)
        if is_even and "codapo_weights" in batch.batch:
            pct = float(self.config.alphaapollo.codapo.get("percentile", 0.75))
            # select_codapo_top_questions excludes pad sentinel rows before top-K. Pad
            # rows are singleton GRPO groups whose codapo_weights are copied from real
            # rows by pad_dataproto_to_divisor; left in, they each contribute a
            # real-valued entry to torch.quantile, shifting the difficulty threshold and
            # inflating codapo_selected_count. The fork selects over real prompts only.
            top_uids = select_codapo_top_questions(
                batch.batch["codapo_weights"], batch.non_tensor_batch["uid"], pct
            )
            anchor = batch.non_tensor_batch["anchor_obs"]
            uids = list(batch.non_tensor_batch["uid"])
            sel = set(top_uids)
            # A selected uid spans multiple step-rows in the every-step-one-row batch;
            # only the first row's anchor_obs is the initial-step question text, while
            # later rows may carry intermediate env observations. Collecting every row
            # would inject non-question strings into the odd-step matching set, so
            # record only the first row per uid.
            uid_to_key = {}
            for i, u in enumerate(uids):
                if u in sel and u not in uid_to_key:
                    uid_to_key[u] = anchor[i]
            self._codapo_next_keys = set(uid_to_key.values())
            metrics["episode/codapo_selected_count"] = len(top_uids)
        return batch
