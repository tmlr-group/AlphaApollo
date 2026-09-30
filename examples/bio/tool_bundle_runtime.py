"""Task-local Environment composition for the first runnable bundle lane.

Retrieval is wired here first. Foundation composition is refused until response
manifest/reference validation is implemented; it must not silently lose grants.
"""

from __future__ import annotations

from pathlib import Path

from alphaapollo.common.environment.bio import build_bio_environment
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio import (
    BioScientificToolExecutor,
    create_retrieval_sandbox,
)
from alphaapollo.common.execution.tools.bio.retrieval import EvidenceSnapshot
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external import session_factory
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

from .tool_bundle_config import ResolvedToolBundle
from .tool_bundle_smoke import check_config


def _unavailable(**_kwargs):
    raise RuntimeError("STATE and benchmark evaluation are not granted by this smoke")


def build_bundle_environment(
    bundle: ResolvedToolBundle,
    *,
    config_dir: Path,
    artifact_store: ArtifactStore,
    manager: SandboxManager | None = None,
):
    """Return a fresh, uninitialized canonical Environment with exact resolved grants."""

    if bundle.effective_tool_ids != ("bio_retrieve",):
        raise ValueError("foundation runtime composition is not implemented yet")
    binding = bundle.config.retrieval
    assert binding is not None
    payload = (config_dir / binding.snapshot.path).read_bytes()
    # Parsing is separate from byte identity: neither check substitutes for the other.
    snapshot = EvidenceSnapshot.from_jsonl(
        payload,
        provider=binding.provider,
        revision=binding.snapshot_revision,
        digest=binding.snapshot.digest,
        query_digest=binding.query_digest,
    )
    if len(snapshot) != binding.record_count:
        raise ValueError("retrieval snapshot record count does not match its binding")
    sandbox = create_retrieval_sandbox(
        image=binding.image,
        artifact_store=artifact_store,
        snapshot_payload=payload,
        provider=binding.provider,
        snapshot_revision=binding.snapshot_revision,
        query_digest=binding.query_digest,
        expected_digest=binding.snapshot.digest,
        expected_record_count=binding.record_count,
        manager=manager,
        captured=True,
    )
    executor = BioScientificToolExecutor(
        artifact_store=artifact_store,
        state_predictor=_unavailable,
        benchmark_validator=_unavailable,
        state_revision="not-granted",
        benchmark_revision="not-granted",
        frozen_candidate_ids=bundle.config.candidate_ids,
        allowed_tool_ids=bundle.effective_tool_ids,
        retrieval_sandbox=sandbox,
    )
    return build_bio_environment(
        executor,
        max_tool_calls=bundle.config.max_tool_calls,
        max_steps=bundle.config.max_steps,
        tool_timeout_s=bundle.config.tool_timeout_s,
        max_observation_stream_bytes=bundle.config.max_observation_stream_bytes,
    )


def run_retrieval_episode(
    config_path: Path,
    *,
    run_root: Path,
    agent: str,
    model: str,
    prompt: str,
):
    """Run one registered external session through the runtime-owned Environment socket.

    Returns the canonical AgentResult, not a new run manifest or readiness claim.
    Real model-call acceptance must still inspect its Environment transitions.
    """

    bundle = check_config(config_path)
    if bundle.effective_tool_ids != ("bio_retrieve",):
        raise ValueError("foundation runtime composition is not implemented yet")
    factory = session_factory(agent)
    run_root.mkdir(parents=True, exist_ok=False)
    environment = build_bundle_environment(
        bundle, config_dir=config_path.parent, artifact_store=ArtifactStore(run_root / "artifacts")
    )
    task = AgentTask(
        task_id=bundle.config.task_id,
        system="Use only the granted scientific tools and cite the returned records.",
        prompt=prompt,
        model=model,
        tools=bundle.effective_tool_ids,
        metadata={"tool_bundle_config_digest": bundle.config_digest},
    )

    def environment_for(received: AgentTask):
        if received.task_id != task.task_id or received.tools != bundle.effective_tool_ids:
            raise ValueError("task identity or grants do not match the resolved bundle")
        return environment

    runtime = ExternalAgentRuntime(
        factory,
        agent=agent,
        model=model,
        workspace_root=run_root / "workspace",
        keep_workspaces=True,
        environment_factory=environment_for,
    )
    try:
        return runtime.run(task)
    finally:
        runtime.close()
