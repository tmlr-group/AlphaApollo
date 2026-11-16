"""Input ownership/cache boundaries only. Actual models are qualified separately."""

import hashlib
import threading
from collections import OrderedDict

import pytest

from alphaapollo.domains.robotics.tools.serving.grounded_sam2 import GroundedSAM2


def fixture(tmp_path):
    raw = b"constructed-byte-ownership-fixture"
    digest = hashlib.sha256(raw).hexdigest()
    path = tmp_path / digest[:2] / digest
    path.parent.mkdir()
    path.write_bytes(raw)
    p = object.__new__(GroundedSAM2)
    p.root = tmp_path
    p.max_wait_s = 0.01
    p.lock = threading.Lock()
    p.cache = OrderedDict()
    p.cache_entries = 2
    calls = []

    def forward(*args):
        calls.append(args)
        return {
            "items": [],
            "metadata": {
                "inference_receipt": {
                    "id": "actual-fixture-forward",
                    "boundary": "model_forward",
                    "status": "returned",
                }
            },
        }

    p._forward = forward
    o = {
        "rgb_views": [
            {
                "name": "fixed_camera",
                "orientation": "upright",
                "image_handle": {"artifact_id": digest},
            }
        ]
    }
    return p, o, path, calls


def test_cache_carries_origin_and_does_not_invent_forward(tmp_path):
    p, o, path, calls = fixture(tmp_path)
    first = p.inspect(observation=o, query="shape")
    second = p.inspect(observation=o, query="shape")
    assert len(calls) == 1 and first["metadata"]["inference_receipt"]["boundary"] == "model_forward"
    receipt = second["metadata"]["inference_receipt"]
    assert (
        receipt["boundary"] == "model_cache"
        and receipt["origin_forward_receipt"]["id"] == "actual-fixture-forward"
    )
    p.inspect(observation=o, query="another shape")
    assert len(calls) == 2
    path.write_bytes(b"tampered-under-same-cas-name")
    with pytest.raises(ValueError, match="RGB artifact"):
        p.inspect(observation=o, query="shape")
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        "traversal",
        "duplicate_camera",
        "unknown_orientation",
        "oversized_query",
        "invalid_threshold",
    ],
)
def test_invalid_input_rejected_before_forward(tmp_path, change):
    p, o, path, calls = fixture(tmp_path)
    kwargs = {"observation": o, "query": "shape"}
    if change == "traversal":
        o["rgb_views"][0]["image_handle"]["artifact_id"] = "../private"
    elif change == "duplicate_camera":
        o["rgb_views"] *= 2
    elif change == "unknown_orientation":
        o["rgb_views"][0]["orientation"] = "invented_axes"
    elif change == "oversized_query":
        kwargs["query"] = "x" * 257
    elif change == "invalid_threshold":
        kwargs["min_score"] = float("nan")
    with pytest.raises(ValueError):
        p.inspect(**kwargs)
    assert calls == []


@pytest.mark.parametrize("producer", [None, "grounded-sam2"])
def test_shared_renderer_records_the_actual_producer(tmp_path, monkeypatch, producer):
    import numpy as np

    from alphaapollo.domains.robotics.tools.serving.sam3 import _store_overlay
    from alphaapollo.tool_execution.workspace import ArtifactStore

    recorded = []
    put = ArtifactStore.put

    def record(self, data, **kwargs):
        recorded.append(kwargs["created_by"])
        return put(self, data, **kwargs)

    monkeypatch.setattr(ArtifactStore, "put", record)
    kwargs = {} if producer is None else {"created_by": producer}
    digest = _store_overlay(np.zeros((16, 16, 3), dtype=np.uint8), [], tmp_path, **kwargs)
    assert (tmp_path / digest[:2] / digest).exists()
    assert recorded == ["sam3-hf" if producer is None else producer]
