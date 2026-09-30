"""Two-run execution replay for the engineering smoke, not model acceptance.

Projection v1 preserves all scientific data and stable receipt identities. It
replaces only generated DE-parent IDs with the verified parent's science digest.
Original observations, receipts and content-addressed artifacts remain untouched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.tools.bio import EvidenceEnvelope
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)

from .tool_bundle_config import FIRST_RELEASE_TOOL_IDS
from .tool_bundle_inputs import read_bound_bytes
from .tool_bundle_runtime import build_bundle_environment
from .tool_bundle_smoke import check_config

PROJECTION_REVISION = "bio-tool-bundle-science-v1"


def _digest(value):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def scientific_projection(tool, observation, store, *, expected_inputs, image):
    if observation.get("ok") is not True or observation.get("exit_code") != 0:
        raise ValueError(f"{tool} did not execute successfully")
    body = json.loads(observation["stdout"])
    if tool == "response_matrix_inspect":
        data = {
            key: value
            for key, value in body.items()
            if key not in {"sandbox_receipt", "evidence_artifact_id", "artifacts"}
        }
        receipt = body["sandbox_receipt"]
    else:
        data = {key: value for key, value in body["result"].items() if key != "sandbox_receipt"}
        receipt = body["result"]["sandbox_receipt"]
    envelopes = []
    for raw_ref in observation["artifacts"]:
        ref = ArtifactRef.model_validate(raw_ref)
        artifact = json.loads(store.get(ref))
        if artifact.get("revision") == "apollo-bio-sandbox-v1":
            envelopes.append(EvidenceEnvelope.model_validate_json(json.dumps(artifact)))
        elif artifact.get("data") != data or artifact.get("sandbox_receipt") != receipt:
            raise ValueError("published result disagrees with its retained artifact")
    if len(envelopes) != 1:
        raise ValueError("one canonical sandbox envelope is required")
    envelope = envelopes[0]
    if envelope.provenance.tool_id != tool or envelope.data != data:
        raise ValueError("sandbox envelope disagrees with the model-visible scientific result")
    if envelope.kind != f"{tool}_evidence" or envelope.artifacts:
        raise ValueError("unexpected sandbox envelope kind or output artifact")
    if envelope.sandbox_receipt.model_dump(mode="json") != receipt:
        raise ValueError("model-visible receipt disagrees with the retained receipt")
    if receipt["image_digest"] != image.split("@", 1)[1]:
        raise ValueError("receipt image differs from the task binding")
    if receipt["exit_code"] != 0 or receipt["timed_out"]:
        raise ValueError("sandbox receipt does not attest successful execution")
    if envelope.provenance.backend_digest != receipt["image_digest"]:
        raise ValueError("envelope backend identity differs from the receipt")
    if receipt["output_digest"] != _digest({"data": data, "outputs": []}):
        raise ValueError("receipt output digest does not cover the scientific content")
    if tuple(envelope.provenance.input_artifact_ids) != tuple(expected_inputs):
        raise ValueError("sandbox envelope has the wrong input lineage")
    return {
        "data": data,
        "image_digest": receipt["image_digest"],
        "policy_digest": receipt["policy_digest"],
        "output_digest": receipt["output_digest"],
        "captured": envelope.provenance.captured,
        "kind": envelope.kind,
        "revision": envelope.revision,
        "source": envelope.provenance.source,
        "backend_revision": envelope.provenance.backend_revision,
        "coverage": None
        if envelope.coverage is None
        else envelope.coverage.model_dump(mode="json"),
        "inputs": list(expected_inputs.values()),
    }


def run_replay_check(config_path: Path, run_root: Path, *, manager=None):
    bundle = check_config(config_path)
    if bundle.effective_tool_ids != FIRST_RELEASE_TOOL_IDS:
        raise ValueError("six-tool replay requires every first-release tool")
    foundation = bundle.config.foundation
    retrieval = bundle.config.retrieval
    assert (
        foundation is not None and retrieval is not None and foundation.pathway_profile is not None
    )
    profile_bytes = read_bound_bytes(
        foundation.pathway_profile, config_path.parent, max_bytes=16 * 1024 * 1024
    )
    profile = json.loads(profile_bytes)
    features = sorted(profile["universe_gene_ids"])[:2]
    run_root.mkdir(parents=True, exist_ok=False)
    projections = []
    for index in range(2):
        directory = run_root / f"replay-{index}"
        store = ArtifactStore(directory / "artifacts")
        environment = build_bundle_environment(
            bundle, config_dir=config_path.parent, artifact_store=store, manager=manager
        )
        environment.init(session_id=f"bundle-replay-{index}", actor="engineering-check")
        owner = RuntimeEnvironmentSocket(environment, directory / "endpoint.json")
        observations = {}
        science = {}
        differential_id = None
        try:
            bridge = EnvironmentSocketToolBridge(directory / "endpoint.json")
            for tool in FIRST_RELEASE_TOOL_IDS:
                matrix_id = foundation.response_matrix.digest.removeprefix("sha256:")
                expected_inputs = {matrix_id: foundation.response_matrix.digest}
                image = foundation.image
                manifest_id = foundation.response_manifest.digest.removeprefix("sha256:")
                arguments = {"response_manifest_artifact_id": manifest_id}
                if tool == "feature_lookup":
                    arguments["feature_ids"] = features
                elif tool == "differential_expression":
                    arguments["top_n"] = 20
                elif tool == "pathway_enrich":
                    arguments = {
                        "differential_expression_artifact_id": differential_id,
                        "top_n": 10,
                    }
                    # The sandbox stages the normalized profile, not its source whitespace.
                    from alphaapollo.common.execution.tools.bio import PathwayEnrichmentProfile

                    profile_digest = _digest(PathwayEnrichmentProfile(**profile).to_payload())
                    expected_inputs = {
                        differential_id: _digest(science["differential_expression"]),
                        profile_digest.removeprefix("sha256:"): profile_digest,
                    }
                elif tool == "bio_retrieve":
                    arguments = {
                        "candidate_ids": list(bundle.config.candidate_ids),
                        "evidence_kinds": ["literature", "gene"],
                        "max_records_per_candidate": 2,
                    }
                    expected_inputs = {
                        retrieval.snapshot.digest.removeprefix("sha256:"): retrieval.snapshot.digest
                    }
                    image = retrieval.image
                observation = bridge.dispatch(
                    {
                        "id": f"replay-{index}-{tool}",
                        "function": {"name": tool, "arguments": arguments},
                    },
                    None,
                ).observation_payload()
                observations[tool] = observation
                # Retain failed observations too; a broken run must stay inspectable.
                (directory / "observations.json").write_text(
                    json.dumps(observations, indent=2, sort_keys=True)
                )
                science[tool] = scientific_projection(
                    tool, observation, store, expected_inputs=expected_inputs, image=image
                )
                if tool == "differential_expression":
                    differential_id = json.loads(observation["stdout"])["artifact"]["id"]
            projections.append(science)
        finally:
            owner.close()
            environment.close()
    if projections[0] != projections[1]:
        raise ValueError("scientific replay differs across executions")
    report = {
        "status": "execution_replay_passed",
        "model_acceptance": "not_run",
        "input_origin": bundle.config.input_origin,
        "config_digest": bundle.config_digest,
        "projection_revision": PROJECTION_REVISION,
        "tools": projections[0],
    }
    (run_root / "checks.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report
