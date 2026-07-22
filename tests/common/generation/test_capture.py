from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation.capture import (
    CaptureCompletenessError,
    CaptureError,
    InferenceCaptureInput,
    InferenceRecorder,
    RolloutAlignmentError,
    RolloutExecutionError,
)
from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
    SamplingOptions,
)
from alphaapollo.learning.adapters import DataProtoAdapter, DataProtoRestoreError
from alphaapollo.schema import CapturePolicy, CapturePreset, CaptureStatus


def _rollout_tensors(batch_size: int = 2) -> dict[str, np.ndarray]:
    return {
        "prompts": np.arange(batch_size * 3).reshape(batch_size, 3),
        "responses": np.arange(batch_size * 2).reshape(batch_size, 2),
        "input_ids": np.arange(batch_size * 5).reshape(batch_size, 5),
        "rollout_log_probs": np.zeros((batch_size, 2), dtype=np.float32),
        "attention_mask": np.ones((batch_size, 5), dtype=np.int64),
        "position_ids": np.tile(np.arange(5), (batch_size, 1)),
    }


def test_training_capture_round_trips_v2_fields_and_object_arrays(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    recorder = InferenceRecorder(store)
    raw_prompt = np.array(
        [[{"role": "user", "content": "one"}], [{"role": "user", "content": "two"}]],
        dtype=object,
    )
    record = recorder.capture(
        InferenceCaptureInput(
            model="test-model",
            request={"messages": [{"role": "user", "content": "question"}]},
            response={"candidates": [{"content": "answer"}]},
            tensor_batch=_rollout_tensors(),
            non_tensor_batch={"raw_prompt": raw_prompt, "uid": np.array(["a", "b"])},
            meta_info={"eos_token_id": 2, "do_sample": True},
        )
    )

    assert record.batch_size == 2
    assert record.non_tensor_batch["raw_prompt"].encoding == "json-array"
    assert set(record.tensor_batch) == set(_rollout_tensors())
    assert all(item.status == CaptureStatus.CAPTURED for item in record.dispositions)

    class FakeDataProto:
        @classmethod
        def from_dict(cls, *, tensors, non_tensors, meta_info):
            return {"tensors": tensors, "non_tensors": non_tensors, "meta_info": meta_info}

    restored = DataProtoAdapter(
        store,
        dataproto_class=FakeDataProto,
        tensor_factory=lambda value: value,
    ).restore(record)
    np.testing.assert_array_equal(restored["tensors"]["input_ids"], _rollout_tensors()["input_ids"])
    assert restored["non_tensors"]["raw_prompt"][0][0]["content"] == "one"
    assert restored["meta_info"] == {"eos_token_id": 2, "do_sample": True}


def test_list_valued_object_array_preserves_one_dimensional_shape(tmp_path) -> None:
    store = ArtifactStore(tmp_path)
    raw_prompt_ids = np.empty(2, dtype=object)
    raw_prompt_ids[0] = [1, 2]
    raw_prompt_ids[1] = [3, 4, 5]
    record = InferenceRecorder(store).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch=_rollout_tensors(),
            non_tensor_batch={"raw_prompt_ids": raw_prompt_ids},
        )
    )

    class FakeDataProto:
        @classmethod
        def from_dict(cls, *, tensors, non_tensors, meta_info):
            return non_tensors

    restored = DataProtoAdapter(
        store,
        dataproto_class=FakeDataProto,
        tensor_factory=lambda value: value,
    ).restore(record)
    assert restored["raw_prompt_ids"].shape == (2,)
    assert restored["raw_prompt_ids"].tolist() == [[1, 2], [3, 4, 5]]


def test_capture_and_store_persists_a_validated_manifest(tmp_path) -> None:
    store = ArtifactStore(tmp_path)
    recorder = InferenceRecorder(store)
    stored = recorder.capture_and_store(
        InferenceCaptureInput(model="m", tensor_batch=_rollout_tensors())
    )
    assert recorder.load_record(stored.manifest_ref) == stored.record


def test_stored_capture_is_hash_bound_and_returns_fresh_deep_snapshots(tmp_path) -> None:
    recorder = InferenceRecorder(ArtifactStore(tmp_path))
    stored = recorder.capture_and_store(
        InferenceCaptureInput(model="m", tensor_batch=_rollout_tensors())
    )

    first = stored.record
    first.tensor_batch["input_ids"].shape[0] = 999

    second = stored.record
    assert second.tensor_batch["input_ids"].shape[0] == 2
    assert recorder.load_record(stored.manifest_ref) == second

    first_ref = stored.manifest_ref
    first_ref.contamination_flags.append("mutated")
    assert stored.manifest_ref.contamination_flags == []

    wrong_ref = stored.manifest_ref.model_copy(update={"hash": "0" * 64})
    with pytest.raises(CaptureError, match="manifest hash"):
        type(stored)(second, wrong_ref)


def test_run_rollout_captures_input_before_backend_pops_it(tmp_path) -> None:
    class Proto:
        def __init__(self, batch, non_tensor_batch=None, meta_info=None):
            self.batch = batch
            self.non_tensor_batch = non_tensor_batch or {}
            self.meta_info = meta_info or {}

    prompts = Proto(
        {"input_ids": np.array([[1, 2]])},
        {"raw_prompt_ids": np.array([[1, 2]], dtype=object)},
        {"eos_token_id": 2},
    )

    def rollout(value):
        value.non_tensor_batch.pop("raw_prompt_ids")
        return Proto(_rollout_tensors(batch_size=2))

    _, stored = InferenceRecorder(ArtifactStore(tmp_path)).run_rollout_and_capture(
        rollout,
        prompts,
        model="m",
        sample_mapping_factory=lambda _prompts, _outputs: [0, 0],
    )
    assert "raw_prompt_ids" not in prompts.non_tensor_batch
    assert stored.record.input_batch_size == 1
    assert stored.record.batch_size == 2
    assert "raw_prompt_ids" in stored.record.input_non_tensor_batch
    assert stored.record.output_to_input is not None
    input_record = InferenceRecorder(ArtifactStore(tmp_path)).load_record(
        stored.record.input_manifest_ref
    )
    output_record = InferenceRecorder(ArtifactStore(tmp_path)).load_record(
        stored.record.output_manifest_ref
    )
    assert len({input_record.record_id, output_record.record_id, stored.record.record_id}) == 3


def test_rollout_failure_preserves_input_manifest(tmp_path) -> None:
    class Proto:
        batch = {"input_ids": np.array([[1, 2]])}
        non_tensor_batch = {"raw_prompt_ids": np.array([[1, 2]], dtype=object)}
        meta_info = {}

    def fail(prompts):
        prompts.non_tensor_batch.pop("raw_prompt_ids")
        raise RuntimeError("backend failed")

    recorder = InferenceRecorder(ArtifactStore(tmp_path))
    with pytest.raises(RolloutExecutionError) as caught:
        recorder.run_rollout_and_capture(
            fail,
            Proto(),
            model="m",
            request={"messages": [{"role": "user", "content": "q"}]},
            session_id="session-1",
            request_id="request-1",
        )
    stored = caught.value.input_capture
    reloaded = recorder.load_record(stored.manifest_ref)
    assert "raw_prompt_ids" in reloaded.input_non_tensor_batch
    assert reloaded.request == {"messages": [{"role": "user", "content": "q"}]}
    assert reloaded.session_id == "session-1"
    assert reloaded.request_id == "request-1"


def test_post_rollout_capture_failure_preserves_input_manifest(tmp_path) -> None:
    class Proto:
        batch = {"input_ids": np.array([[1, 2]])}
        non_tensor_batch = {}
        meta_info = {}

    recorder = InferenceRecorder(ArtifactStore(tmp_path))
    with pytest.raises(RolloutExecutionError, match="output_capture") as caught:
        recorder.run_rollout_and_capture(
            lambda _prompts: Proto(),
            Proto(),
            model="m",
            response_factory=lambda _outputs: (_ for _ in ()).throw(RuntimeError("bad")),
            request_id="request-2",
        )

    assert caught.value.stage == "output_capture"
    assert recorder.load_record(caught.value.input_capture.manifest_ref).request_id == "request-2"


def test_final_manifest_failure_preserves_both_stage_manifests(tmp_path, monkeypatch) -> None:
    class Proto:
        def __init__(self, batch):
            self.batch = batch
            self.non_tensor_batch = {}
            self.meta_info = {}

    recorder = InferenceRecorder(ArtifactStore(tmp_path))
    original = recorder.store_record
    calls = 0

    def fail_final(record):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("disk full")
        return original(record)

    monkeypatch.setattr(recorder, "store_record", fail_final)
    with pytest.raises(RolloutAlignmentError, match="final aligned capture") as caught:
        recorder.run_rollout_and_capture(
            lambda _prompts: Proto(_rollout_tensors(batch_size=1)),
            Proto({"input_ids": np.array([[1, 2]])}),
            model="m",
        )

    assert recorder.load_record(caught.value.input_capture.manifest_ref)
    assert recorder.load_record(caught.value.output_capture.manifest_ref)


def test_rollout_mapping_rejects_values_that_are_not_strict_integers(tmp_path) -> None:
    class Proto:
        def __init__(self, batch):
            self.batch = batch
            self.non_tensor_batch = {}
            self.meta_info = {}

    prompts = Proto({"input_ids": np.array([[1, 2]])})
    with pytest.raises(RolloutAlignmentError, match="strict integers"):
        InferenceRecorder(ArtifactStore(tmp_path)).run_rollout_and_capture(
            lambda _prompts: Proto(_rollout_tensors(batch_size=2)),
            prompts,
            model="m",
            sample_mapping_factory=lambda _prompts, _outputs: [0.9, 0.1],
        )


def test_dataproto_restore_revalidates_mapping_range(tmp_path) -> None:
    class Proto:
        def __init__(self, batch):
            self.batch = batch
            self.non_tensor_batch = {}
            self.meta_info = {}

    recorder = InferenceRecorder(ArtifactStore(tmp_path))
    _, stored = recorder.run_rollout_and_capture(
        lambda _prompts: Proto(_rollout_tensors(batch_size=2)),
        Proto({"input_ids": np.array([[1, 2]])}),
        model="m",
        sample_mapping_factory=lambda _prompts, _outputs: [0, 0],
    )
    invalid_mapping = recorder._store_array(  # noqa: SLF001 - corruption regression fixture
        np.array([0, 1], dtype=np.int64),
        "alignment.output_to_input",
        tensor=False,
    )
    corrupted = stored.record.model_copy(update={"output_to_input": invalid_mapping})

    class FakeDataProto:
        @classmethod
        def from_dict(cls, *, tensors, non_tensors, meta_info):
            return tensors, non_tensors, meta_info

    with pytest.raises(DataProtoRestoreError, match="invalid input row"):
        DataProtoAdapter(
            recorder._artifacts,  # noqa: SLF001 - uses the fixture's content store
            dataproto_class=FakeDataProto,
            tensor_factory=lambda value: value,
        ).restore(corrupted)


def test_rollout_refuses_to_guess_different_batch_alignment(tmp_path) -> None:
    class Proto:
        def __init__(self, batch):
            self.batch = batch
            self.non_tensor_batch = {}
            self.meta_info = {}

    prompts = Proto({"input_ids": np.array([[1, 2]])})
    with pytest.raises(RolloutAlignmentError, match="sample_mapping_factory") as caught:
        InferenceRecorder(ArtifactStore(tmp_path)).run_rollout_and_capture(
            lambda _: Proto(_rollout_tensors(batch_size=2)), prompts, model="m"
        )
    assert caught.value.input_capture.manifest_ref
    assert caught.value.output_capture.manifest_ref


def test_training_capture_does_not_globally_require_optional_rollout_log_probs(
    tmp_path,
) -> None:
    tensors = _rollout_tensors()
    del tensors["rollout_log_probs"]
    record = InferenceRecorder(ArtifactStore(tmp_path)).capture(
        InferenceCaptureInput(model="m", tensor_batch=tensors)
    )

    assert set(record.tensor_batch) == set(tensors)


def test_learning_selected_capture_profile_can_require_rollout_log_probs(tmp_path) -> None:
    tensors = _rollout_tensors()
    del tensors["rollout_log_probs"]
    policy = CapturePolicy(required_tensor_fields={"rollout_log_probs"})

    with pytest.raises(CaptureCompletenessError, match="rollout_log_probs"):
        InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
            InferenceCaptureInput(model="m", tensor_batch=tensors)
        )


def test_capture_policy_exclude_wins_and_raw_requires_allowlist(tmp_path) -> None:
    policy = CapturePolicy(
        preset=CapturePreset.FULL,
        exclude_fields={"tensor.position_ids"},
        capture_raw_backend=True,
        raw_backend_allowlist={"request_output"},
    )
    policy = policy.model_copy(
        update={
            "required_tensor_fields": policy.required_tensor_fields.difference({"position_ids"})
        }
    )
    record = InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch=_rollout_tensors(),
            raw_backend={
                "request_output": {"request_id": "r", "prompt_token_ids": np.array([1, 2])},
                "headers": {"authorization": "secret"},
            },
        )
    )
    dispositions = {item.field: item for item in record.dispositions}
    assert "position_ids" not in record.tensor_batch
    assert dispositions["tensor.position_ids"].status == CaptureStatus.OMITTED
    assert record.raw_backend == {"request_output": {"request_id": "r", "prompt_token_ids": [1, 2]}}
    assert dispositions["raw.headers"].reason_code == "raw_field_not_allowlisted"


def test_training_policy_cannot_exclude_a_required_tensor(tmp_path) -> None:
    policy = CapturePolicy(
        exclude_fields={"tensor.position_ids"},
        required_tensor_fields={"position_ids"},
    )
    with pytest.raises(CaptureCompletenessError, match="position_ids"):
        InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
            InferenceCaptureInput(model="m", tensor_batch=_rollout_tensors())
        )


def test_non_json_meta_is_explicitly_rejected(tmp_path) -> None:
    record = InferenceRecorder(ArtifactStore(tmp_path)).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch=_rollout_tensors(),
            meta_info={"callable": lambda: None},
        )
    )
    item = next(item for item in record.dispositions if item.field == "meta.callable")
    assert item.status == CaptureStatus.REJECTED
    assert item.reason_code == "unsafe_encoding"
    assert "callable" not in record.meta_info


def test_object_array_tensor_is_rejected_instead_of_writing_unreadable_artifact(
    tmp_path,
) -> None:
    policy = CapturePolicy(preset=CapturePreset.SEMANTIC, include_fields={"tensor.optional"})
    record = InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch={"optional": np.array([{"x": 1}], dtype=object)},
        )
    )

    assert "optional" not in record.tensor_batch
    disposition = next(item for item in record.dispositions if item.field == "tensor.optional")
    assert disposition.status is CaptureStatus.REJECTED


@pytest.mark.parametrize("secret_key", ["API.Key", "authToken", "x-api-key"])
def test_secret_key_normalization_cannot_bypass_capture_filter(tmp_path, secret_key: str) -> None:
    record = InferenceRecorder(ArtifactStore(tmp_path)).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch=_rollout_tensors(),
            meta_info={secret_key: "never-store"},
        )
    )

    disposition = next(item for item in record.dispositions if item.field == f"meta.{secret_key}")
    assert disposition.status is CaptureStatus.REJECTED
    assert secret_key not in record.meta_info


def test_secret_is_rejected_even_when_policy_excludes_meta(tmp_path) -> None:
    policy = CapturePolicy(exclude_fields={"meta.*"})
    record = InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
        InferenceCaptureInput(
            model="m",
            tensor_batch=_rollout_tensors(),
            meta_info={"api_key": "never-store"},
        )
    )
    item = next(item for item in record.dispositions if item.field == "meta.api_key")
    assert item.status == CaptureStatus.REJECTED
    assert item.reason_code == "secret_field"


def test_semantic_mode_does_not_require_rollout_tensors(tmp_path) -> None:
    policy = CapturePolicy(preset=CapturePreset.SEMANTIC)
    record = InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
        InferenceCaptureInput(model="api-model", request={"messages": []}, response={"text": "ok"})
    )
    assert record.batch_size is None
    assert record.request == {"messages": []}
    assert record.response == {"text": "ok"}


def test_typed_generation_records_are_normalized(tmp_path) -> None:
    policy = CapturePolicy(preset=CapturePreset.SEMANTIC)
    record = InferenceRecorder(ArtifactStore(tmp_path), policy).capture(
        InferenceCaptureInput(
            model="m",
            request=GenerationRequest(
                model="m",
                messages=[{"role": "user", "content": "q"}],
                sampling=SamplingOptions(temperature=0.0, max_tokens=16),
                provider_options={"chat_template_kwargs": {"enable_thinking": True}},
            ),
            response=GenerationResponse(
                candidates=(GenerationCandidate(content="a"),),
                backend_metadata={"response_id": "response-1", "model": "served-model"},
            ),
            backend_metadata={"request_region": "us-west"},
        )
    )
    assert record.request["messages"][0]["content"] == "q"
    assert record.request["provider_options"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert set(record.request) == {field.name for field in fields(GenerationRequest)}
    assert record.response["candidates"][0]["content"] == "a"
    assert record.backend_metadata == {
        "response_id": "response-1",
        "model": "served-model",
        "request_region": "us-west",
    }


def test_semantic_capture_redacts_only_nested_secret_field(tmp_path) -> None:
    record = InferenceRecorder(ArtifactStore(tmp_path)).capture(
        InferenceCaptureInput(
            model="m",
            request={
                "messages": [{"role": "user", "content": "keep me"}],
                "provider_options": {"token": "never-store", "safe": "keep"},
            },
        )
    )

    assert record.request == {
        "messages": [{"role": "user", "content": "keep me"}],
        "provider_options": {"token": "[REDACTED]", "safe": "keep"},
    }
    dispositions = {item.field: item for item in record.dispositions}
    assert dispositions["semantic.request"].status is CaptureStatus.CAPTURED
    assert dispositions["semantic.request.provider_options.token"].status is CaptureStatus.REJECTED
    assert dispositions["semantic.request.provider_options.token"].reason_code == "secret_field"


def test_full_preset_still_requires_explicit_raw_capture_opt_in(tmp_path) -> None:
    record = InferenceRecorder(
        ArtifactStore(tmp_path), CapturePolicy(preset=CapturePreset.FULL)
    ).capture(InferenceCaptureInput(model="m", raw_backend={"request_output": {"id": "r"}}))

    assert record.raw_backend == {}
    disposition = next(item for item in record.dispositions if item.field == "raw.request_output")
    assert disposition.status is CaptureStatus.OMITTED
    assert disposition.reason_code == "raw_capture_disabled"


def test_torch_raw_round_trip_preserves_bfloat16_when_available(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    fields = {
        "prompts": torch.tensor([[1, 2]], dtype=torch.int64),
        "responses": torch.tensor([[3, 4]], dtype=torch.int64),
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
        "rollout_log_probs": torch.tensor([[-0.2, -0.3]], dtype=torch.bfloat16),
        "attention_mask": torch.ones((1, 4), dtype=torch.int64),
        "position_ids": torch.arange(4, dtype=torch.int64).reshape(1, 4),
    }
    store = ArtifactStore(tmp_path)
    record = InferenceRecorder(store).capture(InferenceCaptureInput(model="m", tensor_batch=fields))

    class FakeDataProto:
        @classmethod
        def from_dict(cls, *, tensors, non_tensors, meta_info):
            return tensors

    restored = DataProtoAdapter(store, dataproto_class=FakeDataProto).restore(record)
    for key, original in fields.items():
        assert restored[key].dtype == original.dtype
        assert torch.equal(restored[key], original)
