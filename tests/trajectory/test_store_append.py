"""TrajectoryStore append-only JSONL + ArtifactStore blob offload (TRAJ-01, D-06).

Asserts the foundational persistence seam:
  - appending N events writes EXACTLY N JSONL lines (one event per line),
  - each line round-trips back via ``TrajectoryEvent.model_validate_json``,
  - ``put_blob`` -> ``get_blob`` round-trips the exact bytes through the injected
    content-addressed ArtifactStore (bulky completions go to the blob store, the
    event payload carries only the returned ArtifactRef),
  - the module import is GPU/Docker-free (no torch/ray/openai/docker pulled),
  - ``append`` fails loud on a non-TrajectoryEvent argument.
"""

from __future__ import annotations

import sys

import pytest

from alphaapollo.schema.models import TrajectoryEvent
from alphaapollo.schema.refs import ArtifactRef, TrajectoryRef
from alphaapollo.trajectory import TrajectoryStore, TrajectoryStoreError


def test_append_writes_one_jsonl_line_per_event(tmp_store, make_event):
    events = [make_event(event_id=f"e-{i}") for i in range(5)]
    for ev in events:
        tmp_store.append(ev)

    raw = tmp_store._jsonl_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    assert len(lines) == len(events), "exactly one JSONL line per appended event"

    for ln, ev in zip(lines, events):
        restored = TrajectoryEvent.model_validate_json(ln)
        assert restored.event_id == ev.event_id
        assert restored == ev, "each line round-trips byte-equal via model_validate_json"


def test_append_rejects_non_event(tmp_store):
    with pytest.raises(TrajectoryStoreError):
        tmp_store.append({"not": "an event"})  # type: ignore[arg-type]


def test_put_blob_get_blob_round_trips_exact_bytes(tmp_store):
    content = b"full model completion: \x00\x01 ... 2 + 2 = 4\n" * 100
    ref = tmp_store.put_blob(content, type_="completion", created_by="proposer")
    assert isinstance(ref, ArtifactRef)
    assert ref.hash, "blob ref carries the content digest"
    assert tmp_store.get_blob(ref) == content, "blob round-trips the exact bytes"


def test_trajectory_ref_points_at_the_log(tmp_store):
    ref = tmp_store.trajectory_ref()
    assert isinstance(ref, TrajectoryRef)
    assert ref.location == str(tmp_store._jsonl_path)


def test_import_is_gpu_docker_free():
    # C-02: importing the store ALONE must NOT pull a heavy runtime dependency. Probe
    # in a FRESH subprocess so a sibling test that imported e.g. openai earlier in
    # THIS process can't leak into a global ``sys.modules`` check — the store's OWN
    # imports are the invariant, not the ambient process state (mirrors the
    # subprocess import-hygiene smoke used in tests/reasoning/test_session_llm.py).
    import subprocess
    import textwrap

    probe = textwrap.dedent(
        """
        import sys
        import alphaapollo.trajectory.store  # noqa: F401
        heavy = [m for m in ("torch", "ray", "openai", "docker") if m in sys.modules]
        if heavy:
            raise SystemExit("importing the store pulled heavy deps: " + repr(heavy))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    assert result.returncode == 0, (result.stdout + result.stderr).strip()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
