"""Six-tool socket composition over constructed scientific input, not model acceptance."""

import hashlib
import io
import json

import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)
from examples.bio.tool_bundle_config import FIRST_RELEASE_TOOL_IDS
from examples.bio.tool_bundle_runtime import build_bundle_environment
from tests.common.execution.tools.bio.test_analysis import (
    _AnalysisBackend,
    _AnalysisManager,
    _model_setup,
    _profile,
)
from tests.common.execution.tools.bio.test_retrieval import _payload, _RetrievalBackend
from tests.examples.bio.test_tool_bundle_config import config_payload, resolve


def captured_config(tmp_path):
    fixture = _model_setup(tmp_path)

    def binding(name, payload):
        (tmp_path / name).write_bytes(payload)
        return {"path": name, "digest": "sha256:" + hashlib.sha256(payload).hexdigest()}

    raw = config_payload()
    raw["candidate_ids"] = ["PERT_A", "PERT_B"]
    raw["requested_tool_ids"] = list(FIRST_RELEASE_TOOL_IDS)
    raw["foundation"] = {
        "image": "localhost/vc@sha256:" + "a" * 64,
        "response_manifest": binding("manifest.json", fixture.store.get(fixture.manifest_ref)),
        "response_matrix": binding("matrix.h5ad", fixture.store.get(fixture.matrix_ref)),
        "pathway_profile": binding("profile.json", json.dumps(_profile().to_payload()).encode()),
        "candidate_column": "candidate_id",
        "cell_context_column": "cell_context_id",
        "control_label": "CONTROL",
    }
    raw["retrieval"]["snapshot"] = binding("snapshot.jsonl", _payload())
    raw["retrieval"]["record_count"] = 4
    return raw


class BundleBackend(_AnalysisBackend):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.requests = []

    def _run(self, request):
        self.calls.append(request["tool_id"])
        self.requests.append(request)
        if request["tool_id"] == "bio_retrieve":
            return _RetrievalBackend._run(self, request)
        if request["tool_id"] == "response_matrix_inspect":
            import anndata

            matrix = anndata.read_h5ad(io.BytesIO(self.files["/workspace/inputs/response.h5ad"]))
            rows, columns = matrix.shape
            return {
                "ndim": 2,
                "shape": [rows, columns],
                "axes": [{"name": "cell", "size": rows}, {"name": "gene", "size": columns}],
                "dtype": str(matrix.X.dtype),
                "storage": "csr",
                "candidate_count": request["arguments"]["candidate_count"],
            }
        return super()._run(request)


@pytest.mark.parametrize("result_budget", [1024 * 1024, 2 * 1024 * 1024])
def test_all_six_tools_share_environment_and_dynamic_de_lineage(
    tmp_path, monkeypatch, result_budget
):
    from examples.bio import tool_bundle_runtime

    create_suite = tool_bundle_runtime.create_analysis_sandbox_suite
    bound_budgets = []

    def capture_budget(**kwargs):
        bound_budgets.append(kwargs["max_result_bytes"])
        return create_suite(**kwargs)

    monkeypatch.setattr(tool_bundle_runtime, "create_analysis_sandbox_suite", capture_budget)
    raw = captured_config(tmp_path)
    raw["max_observation_stream_bytes"] = result_budget
    backend = BundleBackend()
    env = build_bundle_environment(
        resolve(raw),
        config_dir=tmp_path,
        artifact_store=ArtifactStore(tmp_path / "run-artifacts"),
        manager=_AnalysisManager(backend),
    )
    env.init(session_id="six-tools", actor="scientist")
    endpoint = tmp_path / "endpoint.json"
    owner = RuntimeEnvironmentSocket(env, endpoint)

    def call(tool, arguments):
        result = (
            EnvironmentSocketToolBridge(endpoint)
            .dispatch({"id": tool, "function": {"name": tool, "arguments": arguments}}, None)
            .observation_payload()
        )
        assert result["ok"], result
        return json.loads(result["stdout"])

    try:
        manifest = raw["foundation"]["response_manifest"]["digest"].split(":")[1]
        args = {"response_manifest_artifact_id": manifest}
        call("response_matrix_inspect", args)
        call("feature_lookup", args | {"feature_ids": ["GENE_A"]})
        call("anndata_qc", args)
        differential = call("differential_expression", args)
        enriched = call(
            "pathway_enrich",
            {"differential_expression_artifact_id": differential["artifact"]["id"], "top_n": 10},
        )
        assert enriched["result"]["gene_set_revision"] == _profile().revision
        call("bio_retrieve", {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})
        assert backend.calls == list(FIRST_RELEASE_TOOL_IDS)
        de_request = next(
            request
            for request in backend.requests
            if request["tool_id"] == "differential_expression"
        )
        assert de_request["arguments"]["top_n"] == 100
        assert bound_budgets == [result_budget]
        assert len(owner.transitions) == 6
    finally:
        owner.close()
        env.close()


@pytest.mark.parametrize(
    "change", ["matrix_digest", "candidate_order", "profile_digest", "profile_shape"]
)
def test_bad_foundation_bindings_fail_before_sandbox(tmp_path, change):
    raw = captured_config(tmp_path)
    if change == "matrix_digest":
        raw["foundation"]["response_matrix"]["digest"] = "sha256:" + "f" * 64
    elif change == "candidate_order":
        raw["candidate_ids"].reverse()
    elif change == "profile_digest":
        raw["foundation"]["pathway_profile"]["digest"] = "sha256:" + "e" * 64
    else:
        profile = _profile().to_payload()
        profile["universe_gene_ids"] = "AB"
        encoded = json.dumps(profile).encode()
        (tmp_path / "profile.json").write_bytes(encoded)
        raw["foundation"]["pathway_profile"]["digest"] = (
            "sha256:" + hashlib.sha256(encoded).hexdigest()
        )
    backend = BundleBackend()
    with pytest.raises(ValueError):
        build_bundle_environment(
            resolve(raw),
            config_dir=tmp_path,
            artifact_store=ArtifactStore(tmp_path / "run-artifacts"),
            manager=_AnalysisManager(backend),
        )
    assert not backend.calls


def test_foreign_artifact_forged_endpoint_and_terminal_calls_are_refused(tmp_path):
    raw = captured_config(tmp_path)
    backends = [BundleBackend(), BundleBackend()]
    owners = []
    environments = []
    try:
        for index, backend in enumerate(backends):
            config = dict(raw, max_steps=1) if index == 0 else raw
            env = build_bundle_environment(
                resolve(config),
                config_dir=tmp_path,
                artifact_store=ArtifactStore(tmp_path / f"run-{index}"),
                manager=_AnalysisManager(backend),
            )
            env.init(session_id=f"task-{index}", actor="scientist")
            environments.append(env)
            owners.append(RuntimeEnvironmentSocket(env, tmp_path / f"endpoint-{index}.json"))

        def call(index, tool, args):
            return (
                EnvironmentSocketToolBridge(tmp_path / f"endpoint-{index}.json")
                .dispatch({"id": tool, "function": {"name": tool, "arguments": args}}, None)
                .observation_payload()
            )

        manifest = raw["foundation"]["response_manifest"]["digest"].split(":")[1]
        args = {"response_manifest_artifact_id": manifest, "top_n": 8}
        first = call(0, "differential_expression", args)
        assert first["ok"]
        de_id = json.loads(first["stdout"])["artifact"]["id"]
        foreign = call(1, "pathway_enrich", {"differential_expression_artifact_id": de_id})
        assert not foreign["ok"]
        assert not backends[1].calls

        stopped = call(0, "differential_expression", args)
        assert stopped["error"]["code"] == "environment_terminated"
        assert backends[0].calls == ["differential_expression"]

        first_endpoint = json.loads((tmp_path / "endpoint-0.json").read_text())
        second_endpoint = json.loads((tmp_path / "endpoint-1.json").read_text())
        second_endpoint["token"] = first_endpoint["token"]
        forged = tmp_path / "forged.json"
        forged.write_text(json.dumps(second_endpoint))
        rejected = (
            EnvironmentSocketToolBridge(forged)
            .dispatch(
                {
                    "id": "forged",
                    "function": {
                        "name": "anndata_qc",
                        "arguments": {"response_manifest_artifact_id": manifest},
                    },
                },
                None,
            )
            .observation_payload()
        )
        assert not rejected["ok"]
        assert not backends[1].calls
    finally:
        for owner in owners:
            owner.close()
        for env in environments:
            env.close()


@pytest.mark.parametrize("agent", ["claude_code", "pi", "codex_via_pi"])
def test_initial_model_context_has_public_handles_and_feature_ids(tmp_path, monkeypatch, agent):
    from alphaapollo.reasoning.runtime.agent_runtime import AgentResult
    from examples.bio import tool_bundle_runtime as composition

    raw = captured_config(tmp_path)
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))

    class Runtime:
        def run(self, task):
            public = json.loads(task.prompt.split("Task-bound public inputs:\n", 1)[1])
            assert public["candidate_ids"] == raw["candidate_ids"]
            assert public["input_origin"] == "constructed"
            assert public["suggested_feature_ids"] == ["GENE_A", "GENE_B"]
            assert (
                public["response_manifest_artifact_id"]
                == raw["foundation"]["response_manifest"]["digest"].split(":")[1]
            )
            assert str(tmp_path) not in task.prompt
            assert task.tools == FIRST_RELEASE_TOOL_IDS
            return AgentResult(task_id=task.task_id, final_text="test-only", metadata=task.metadata)

        def close(self):
            pass

    def compose(resource, **_kwargs):
        if agent in {"pi", "codex_via_pi"}:
            assert tuple(resource.options["session"]["extra_args"]) == (
                "--no-extensions",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
            )
        return Runtime()

    monkeypatch.setattr(composition, "compose_external_runtime", compose)
    composition.run_tool_bundle_episode(
        config,
        run_root=tmp_path / "run",
        agent=agent,
        model="test",
        prompt="Check the tools.",
    )
