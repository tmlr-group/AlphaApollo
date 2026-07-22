"""Integration contract against the exact verl revision pinned by this repository."""

from __future__ import annotations

import numpy as np
import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation import InferenceRecorder
from alphaapollo.learning.adapters import (
    OUTPUT_TO_INPUT_TENSOR_FIELD,
    DataProtoAdapter,
)

torch = pytest.importorskip("torch")
DataProto = pytest.importorskip("verl.protocol").DataProto


def test_real_verl_dataproto_round_trip_preserves_b_by_n_alignment(tmp_path) -> None:
    """Capture B=2 -> B*n=4 and restore a genuine verl DataProto on CPU."""

    prompts = DataProto.from_dict(
        tensors={"input_ids": torch.tensor([[10, 11], [20, 21]], dtype=torch.int64)},
        non_tensors={"problem_id": np.array(["p0", "p1"], dtype=object)},
        meta_info={"n": 2},
    )
    output_tensors = {
        "prompts": torch.tensor([[10, 11], [10, 11], [20, 21], [20, 21]]),
        "responses": torch.tensor([[30, 31], [32, 33], [40, 41], [42, 43]]),
        "input_ids": torch.tensor(
            [
                [10, 11, 30, 31],
                [10, 11, 32, 33],
                [20, 21, 40, 41],
                [20, 21, 42, 43],
            ]
        ),
        "attention_mask": torch.ones((4, 4), dtype=torch.int64),
        "position_ids": torch.arange(4, dtype=torch.int64).repeat(4, 1),
    }

    def rollout(_prompts):
        return DataProto.from_dict(
            tensors=output_tensors,
            non_tensors={"sample_id": np.array(["p0-0", "p0-1", "p1-0", "p1-1"])},
            meta_info={"backend": "contract-test"},
        )

    store = ArtifactStore(tmp_path)
    _, stored = InferenceRecorder(store).run_rollout_and_capture(
        rollout,
        prompts,
        model="contract-model",
        sample_mapping_factory=lambda _inputs, _outputs: [0, 0, 1, 1],
    )
    restored = DataProtoAdapter(
        store,
        dataproto_class=DataProto,
        output_to_input_tensor_field=OUTPUT_TO_INPUT_TENSOR_FIELD,
    ).restore(stored.record)

    assert isinstance(restored, DataProto)
    assert len(restored) == 4
    assert set(output_tensors).issubset(restored.batch.keys())
    assert "rollout_log_probs" not in restored.batch.keys()
    assert torch.equal(
        restored.batch[OUTPUT_TO_INPUT_TENSOR_FIELD],
        torch.tensor([0, 0, 1, 1], dtype=torch.int64),
    )
    assert restored.non_tensor_batch["sample_id"].tolist() == [
        "p0-0",
        "p0-1",
        "p1-0",
        "p1-1",
    ]
    assert restored.meta_info == {"backend": "contract-test"}
