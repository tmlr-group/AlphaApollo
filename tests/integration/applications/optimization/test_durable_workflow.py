"""Actual Hebe CAS persistence with Apollo's unchanged Workflow codec."""

from dataclasses import replace

import pytest
from alphahebe.artifacts import PromptPatch, RolePromptTarget, text_digest
from alphahebe.runs import IdempotencyConflict, IntegrityError, RunRepository

from alphaapollo.applications.optimization.adapters.workflow import WorkflowArtifactAdapter
from alphaapollo.workflows.config import parse_run_config
from tests.integration.workflows.test_main import _run_mapping


def _adapter(tmp_path):
    config = parse_run_config(_run_mapping(tmp_path))
    repository = RunRepository(tmp_path / "history")
    repository.create_run("loop", {"fixture": "durable-workflow-v1"})
    return config, repository, WorkflowArtifactAdapter(config, repository=repository, run_id="loop")


def _patch(adapter, parent, text="Add the operands."):
    target = RolePromptTarget("solver")
    return PromptPatch(target, text_digest(adapter.read_prompt(parent, target)), text, "fixture")


def test_fresh_repository_reloads_exact_candidate_with_explicit_execution_binding(tmp_path):
    config, repository, adapter = _adapter(tmp_path)
    baseline = adapter.seed_version
    candidate = adapter.materialize(baseline, _patch(adapter, baseline), "candidate")
    assert candidate.parent_version_ids == (baseline.version_id,)
    assert repository.current_version("loop") == baseline.version_id
    # A restart has no access to the first adapter's in-memory config table.
    binding = replace(config, output=replace(config.output, directory=tmp_path / "next"))
    reopened = RunRepository(repository.root)
    restored = WorkflowArtifactAdapter(binding, repository=reopened, run_id="loop")
    loaded = restored.read_config(reopened.get_version(candidate.version_id))
    assert loaded.workflow == adapter.read_config(candidate).workflow
    assert loaded.output.directory == tmp_path / "next"
    assert restored.candidate_digest(loaded) == candidate.artifact_digest
    assert restored.seed_version == baseline
    assert len(reopened.list_versions("loop")) == 2


def test_idempotent_materialization_and_changed_dispatch_refusal(tmp_path):
    _, repository, adapter = _adapter(tmp_path)
    baseline = adapter.seed_version
    patch = _patch(adapter, baseline)
    first = adapter.materialize(baseline, patch, "candidate")
    assert adapter.materialize(baseline, patch, "candidate") == first
    with pytest.raises(IdempotencyConflict):
        adapter.materialize(baseline, _patch(adapter, baseline, "Different prompt"), "candidate")
    assert len(repository.list_versions("loop")) == 2


def test_stale_patch_wrong_run_and_forged_version_refused(tmp_path):
    config, repository, adapter = _adapter(tmp_path)
    seed = adapter.seed_version
    with pytest.raises(ValueError, match="stale"):
        adapter.materialize(seed, replace(_patch(adapter, seed), before_digest="0" * 64), "bad")
    with pytest.raises(ValueError, match="does not belong"):
        adapter.read_config(replace(seed, artifact_digest="0" * 64))
    repository.create_run("other", {})
    other = WorkflowArtifactAdapter(config, repository=repository, run_id="other")
    with pytest.raises(ValueError, match="does not belong"):
        other.read_config(seed)
    assert len(repository.list_versions("loop")) == 1


def test_corrupt_cas_bytes_refused_before_loading(tmp_path):
    _, repository, adapter = _adapter(tmp_path)
    payload = repository.load_payload(adapter.seed_version.version_id).content
    paths = [path for path in (repository.root / "blobs").rglob("*") if path.is_file()]
    blob = next(path for path in paths if path.read_bytes() == payload)
    blob.write_bytes(payload + b" ")
    with pytest.raises(IntegrityError):
        adapter.read_config(adapter.seed_version)
