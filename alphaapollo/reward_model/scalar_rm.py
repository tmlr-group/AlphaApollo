"""
Scalar Reward Model worker.

Loads a SequenceClassification-style scalar reward model (e.g. ArmoRM) and
exposes both:

  - The verl reward-model ``compute_reward(DataProto) -> DataProto`` interface
    (so it is callable from the verl trainer side).

  - A plain text `score(prompt, completion) -> float` interface used by the
    AlphaApollo evolving loop to score (prompt, full_trace) pairs.

The class is decorated with `@ray.remote(num_gpus=1)` so it is scheduled by
Ray as a GPU-owning actor, which is the deployment mode required by Q2
(PRM managed by Ray under verl/workers/reward_model).
"""

import os
from typing import Dict, List, Optional

import ray
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from verl import DataProto


DEFAULT_RM_MODEL = "RLHFlow/ArmoRM-Llama3-8B-v0.1"


def build_rm_input(tokenizer, prompt: str, completion: str) -> str:
    """Chat-template (prompt, completion) text wrapper for ArmoRM.

    Uses ``apply_chat_template`` so the resulting token sequence contains
    the Llama3 special markers that ArmoRM's ``find_token_for_gating``
    expects.  The old manual "<<(user)>> / <<(assistant)>>" format omitted
    those markers and caused a ValueError.
    """
    messages = [
        {"role": "user", "content": (prompt or "").strip()},
        {"role": "assistant", "content": (completion or "").strip()},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


@ray.remote(num_gpus=1)
class ScalarRewardModel:
    """Ray-managed scalar reward model.

    Implements the verl reward-model ``compute_reward(DataProto) -> DataProto``
    interface directly without inheriting a base class (the former fork base
    was removed in verl 0.9).
    The constructor accepts a flat config dict (no Megatron / FSDP wrap)
    because the scoring path here is single-actor inference, not PPO
    pipeline-parallel training.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_RM_MODEL,
        dtype: str = "bfloat16",
        max_length: int = 4096,
        device: str = "cuda",
        config: Optional[Dict] = None,
    ):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

        self.model_path = model_path
        self.max_length = max_length
        self.device = device if torch.cuda.is_available() else "cpu"

        if dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            device_map=None,
        )
        self.model.to(self.device)
        self.model.eval()

    # ------------- verl compute_reward(DataProto) interface -------------

    @torch.no_grad()
    def compute_reward(self, data: DataProto) -> DataProto:
        """Run the scalar RM over already-tokenized DataProto.

        Writes the scalar to the EOS position of a [B, T] reward tensor;
        all other positions are zero. Mirrors the dense-reward convention
        used by MegatronRewardModel.

        Label-ordering assumption: ``outputs.logits`` is taken to be
        ``[B, num_labels]`` with the *last* column (``[:, -1]``) holding the
        scalar reward, following the ArmoRM-style convention where the final
        objective column is the score head. This indexing is intentional and
        recovered verbatim from the fork (minimal-diff policy); it is silently
        wrong only for a SequenceClassification head that orders its labels
        differently. See also ``score()``.
        """
        input_ids = data.batch["input_ids"].to(self.device)
        attention_mask = data.batch["attention_mask"].to(self.device)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [B, num_labels] for SequenceClassification

        if logits.ndim == 2:
            # Last column = scalar reward (ArmoRM-style label ordering); see docstring.
            scalar = logits[:, -1].float()  # [B]
        else:
            scalar = logits.reshape(logits.shape[0], -1)[:, -1].float()

        bsz, seqlen = input_ids.shape
        rm_scores = torch.zeros((bsz, seqlen), dtype=torch.float32, device=self.device)
        # EOS position = last non-pad token per row
        eos_pos = attention_mask.long().sum(dim=-1) - 1
        eos_pos = eos_pos.clamp(min=0)
        rm_scores[torch.arange(bsz, device=self.device), eos_pos] = scalar

        return DataProto.from_dict({"rm_scores": rm_scores.cpu()})

    # ------------- text interface for evolving loop -------------

    @torch.no_grad()
    def score(self, prompt: str, completion: str) -> float:
        text = build_rm_input(self.tokenizer, prompt, completion)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        logits = outputs.logits
        # Single (unbatched) input: row 0, last column = scalar reward, the same
        # ArmoRM-style last-column label-ordering assumption as compute_reward().
        # score_batch() loops this per item rather than true batching (out of v1
        # perf scope); both indexing and batching are kept verbatim from the fork.
        if logits.ndim == 2:
            value = logits[0, -1].float().item()
        else:
            value = logits.reshape(-1)[-1].float().item()
        return float(value)

    def score_batch(self, items: List[Dict[str, str]]) -> List[float]:
        return [self.score(item["prompt"], item["completion"]) for item in items]

    def health(self) -> Dict[str, str]:
        return {
            "status": "ok",
            "model_path": self.model_path,
            "device": self.device,
        }
