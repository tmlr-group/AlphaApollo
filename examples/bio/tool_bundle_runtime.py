"""Task-local canonical Environment composition for the six-tool bundle."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

from alphaapollo.common.environment.bio import build_bio_environment
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio import (
    BioScientificToolExecutor,
    create_analysis_sandbox_suite,
    create_response_matrix_sandbox,
    create_retrieval_sandbox,
)
from alphaapollo.common.execution.tools.bio.analysis_sandbox import ANALYSIS_TOOL_IDS
from alphaapollo.common.execution.tools.bio.retrieval import EvidenceSnapshot
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import BRIDGE_SERVER_NAME
from alphaapollo.workflows.config import ResourceConfig
from alphaapollo.workflows.data import IncrementalWorkflowRecorder
from alphaapollo.workflows.records import StepResult
from alphaapollo.workflows.resources import (
    compose_external_runtime,
    validate_external_runtime_config,
)

from .tool_bundle_config import ResolvedToolBundle
from .tool_bundle_inputs import read_bound_bytes, stage_foundation_inputs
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

    granted = ()
    suite = None
    inspection = None
    foundation = bundle.config.foundation
    if foundation is not None:
        manifest, matrix, profile = stage_foundation_inputs(
            foundation,
            root=config_dir,
            store=artifact_store,
            candidate_ids=bundle.config.candidate_ids,
        )
        granted = (manifest, matrix)
        if set(bundle.effective_tool_ids) & ANALYSIS_TOOL_IDS:
            if profile is None:
                raise ValueError("the existing analysis suite requires a pathway profile")
            suite = create_analysis_sandbox_suite(
                image=foundation.image,
                artifact_store=artifact_store,
                pathway_profile=profile,
                candidate_column=foundation.candidate_column,
                cell_context_column=foundation.cell_context_column,
                control_label=foundation.control_label,
                manager=manager,
                captured=bundle.config.input_origin == "captured",
                max_result_bytes=bundle.config.max_observation_stream_bytes,
            )
        if "response_matrix_inspect" in bundle.effective_tool_ids:
            inspection = create_response_matrix_sandbox(
                image=foundation.image,
                artifact_store=artifact_store,
                manager=manager,
                captured=bundle.config.input_origin == "captured",
            )
    sandbox = _retrieval_binding(bundle, config_dir, artifact_store, manager)
    executor = BioScientificToolExecutor(
        artifact_store=artifact_store,
        state_predictor=_unavailable,
        benchmark_validator=_unavailable,
        state_revision="not-granted",
        benchmark_revision="not-granted",
        frozen_candidate_ids=bundle.config.candidate_ids,
        allowed_tool_ids=bundle.effective_tool_ids,
        granted_artifacts=granted,
        analysis_sandbox_suite=suite,
        response_matrix_sandbox=inspection,
        retrieval_sandbox=sandbox,
    )
    return build_bio_environment(
        executor,
        max_tool_calls=bundle.config.max_tool_calls,
        max_steps=bundle.config.max_steps,
        tool_timeout_s=bundle.config.tool_timeout_s,
        max_observation_stream_bytes=bundle.config.max_observation_stream_bytes,
    )


def _retrieval_binding(bundle, config_dir, artifact_store, manager):
    binding = bundle.config.retrieval
    if binding is None:
        return None
    payload = read_bound_bytes(binding.snapshot, config_dir, max_bytes=256 * 1024 * 1024)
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
    return create_retrieval_sandbox(
        image=binding.image,
        artifact_store=artifact_store,
        snapshot_payload=payload,
        provider=binding.provider,
        snapshot_revision=binding.snapshot_revision,
        query_digest=binding.query_digest,
        expected_digest=binding.snapshot.digest,
        expected_record_count=binding.record_count,
        manager=manager,
        captured=bundle.config.input_origin == "captured",
    )


def run_tool_bundle_episode(
    config_path: Path,
    *,
    run_root: Path,
    agent: str,
    model: str,
    prompt: str,
    thinking: str | None = None,
):
    """Run one registered external session through the runtime-owned Environment socket.

    Returns the canonical AgentResult, not a new run manifest or readiness claim.
    Real model-call acceptance must still inspect its Environment transitions.
    """

    bundle = check_config(config_path)
    session_options = {"timeout_s": 600.0}
    if thinking is not None:
        session_options["thinking"] = thinking
    if agent == "claude_code":
        # Enable only the task's MCP tools; native tools and inherited settings
        # are disabled by the canonical Environment-backed session composer.
        session_options.update(
            safe_mode=False,
            extra_args=(
                "--allowedTools",
                *(f"mcp__{BRIDGE_SERVER_NAME}__{tool}" for tool in bundle.effective_tool_ids),
            ),
        )
    elif agent in {"pi", "codex_via_pi"}:
        # The Pi session owns discovery isolation so its explicit Apollo bridge
        # extension remains available while user and project resources stay off.
        session_options["isolate_discovery"] = True
    resource = ResourceConfig(
        type="external",
        options={
            "agent": agent,
            "model": model,
            "workspace_root": str(run_root / "workspace"),
            "keep_workspaces": True,
            "session": session_options,
        },
    )
    validate_external_runtime_config(
        resource, tool_ids=bundle.effective_tool_ids, environment_backed=True
    )
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "resolved-tool-bundle.json").write_text(bundle.model_dump_json(indent=2))
    recorder = IncrementalWorkflowRecorder(run_root / "trajectory")
    environment = build_bundle_environment(
        bundle, config_dir=config_path.parent, artifact_store=ArtifactStore(run_root / "artifacts")
    )
    public_inputs = {
        "candidate_ids": list(bundle.config.candidate_ids),
        "input_origin": bundle.config.input_origin,
    }
    if bundle.config.foundation is not None:
        public_inputs["response_manifest_artifact_id"] = (
            bundle.config.foundation.response_manifest.digest.removeprefix("sha256:")
        )
        if bundle.config.foundation.pathway_profile is not None:
            profile = json.loads(
                read_bound_bytes(
                    bundle.config.foundation.pathway_profile,
                    config_path.parent,
                    max_bytes=16 * 1024 * 1024,
                )
            )
            public_inputs["suggested_feature_ids"] = sorted(set(profile["universe_gene_ids"]))[:2]
    task = AgentTask(
        task_id=bundle.config.task_id,
        system="Use only the granted scientific tools and cite the returned records.",
        prompt=prompt + "\nTask-bound public inputs:\n" + json.dumps(public_inputs, sort_keys=True),
        model=model,
        tools=bundle.effective_tool_ids,
        metadata={
            "tool_bundle_config_digest": bundle.config_digest,
            "effective_tool_ids": bundle.effective_tool_ids,
            **({"thinking": thinking} if thinking is not None else {}),
        },
    )

    def environment_for(received: AgentTask):
        if received.task_id != task.task_id or received.tools != bundle.effective_tool_ids:
            raise ValueError("task identity or grants do not match the resolved bundle")
        return environment

    with ExitStack() as cleanup:
        cleanup.callback(environment.close)
        runtime = compose_external_runtime(
            resource, tool_ids=bundle.effective_tool_ids, environment_factory=environment_for
        )
        cleanup.callback(runtime.close)
        result = runtime.run(task)
        recorder.record(
            StepResult(
                input_id=task.task_id,
                step_id="scientific-tools",
                role="scientist",
                iteration=1,
                branch_index=0,
                output=result,
            )
        )
        return result


# Preserve the callable introduced by the retrieval-only draft.
run_retrieval_episode = run_tool_bundle_episode
