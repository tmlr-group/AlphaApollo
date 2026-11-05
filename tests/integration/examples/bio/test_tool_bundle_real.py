"""Opt-in actual-image replay and independent upstream-native comparisons.

Uses constructed inputs unless BIO_TOOL_BUNDLE_CONFIG names an approved capture.
No model call is made. Tolerances are fixed here before executing the comparisons.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from examples.bio.tool_bundle_replay import run_replay_check
from tests.integration.examples.bio.test_tool_bundle_foundation import captured_config


@pytest.mark.skipif(
    not os.environ.get("BIO_BUNDLE_ANALYSIS_IMAGE")
    or not os.environ.get("BIO_BUNDLE_RETRIEVAL_IMAGE"),
    reason="requires both digest-pinned bundle images",
)
def test_real_failure_retains_evidence_and_releases_hardened_container(tmp_path):
    import hashlib

    from alphaapollo.tool_execution.sandbox.manager import SandboxManager

    raw = captured_config(tmp_path)
    raw["foundation"]["image"] = os.environ["BIO_BUNDLE_ANALYSIS_IMAGE"]
    raw["retrieval"]["image"] = os.environ["BIO_BUNDLE_RETRIEVAL_IMAGE"]
    broken = b"not an H5AD file"
    digest = hashlib.sha256(broken).hexdigest()
    (tmp_path / "matrix.h5ad").write_bytes(broken)
    raw["foundation"]["response_matrix"]["digest"] = "sha256:" + digest
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["data"]["predicted_cells_artifact_id"] = digest
    encoded = json.dumps(manifest).encode()
    (tmp_path / "manifest.json").write_bytes(encoded)
    raw["foundation"]["response_manifest"]["digest"] = (
        "sha256:" + hashlib.sha256(encoded).hexdigest()
    )
    config = tmp_path / "broken-bundle.json"
    config.write_text(json.dumps(raw))
    names = []
    verified_policies = []
    policy_failures = []

    class ObservedManager(SandboxManager):
        def acquire(self, *args, **kwargs):
            backend = super().acquire(*args, **kwargs)
            names.append(backend.container_name)
            try:
                inspected = subprocess.run(
                    ["podman", "inspect", backend.container_name],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=15,
                )
                state = json.loads(inspected.stdout)[0]
                policy = state["HostConfig"]
                assert policy["NetworkMode"] == "none"
                assert policy["ReadonlyRootfs"] is True
                assert policy["Privileged"] is False
                assert policy["Memory"] == 2 * 1024 * 1024 * 1024
                assert policy["PidsLimit"] == 64
                process = backend.exec_argv(["cat", "/proc/self/status"])
                assert process.exit_code == 0
                status = dict(
                    line.split(":", 1) for line in process.stdout.splitlines() if ":" in line
                )
                assert int(status["CapEff"].strip(), 16) == 0
                assert int(status["CapBnd"].strip(), 16) == 0
                assert status["NoNewPrivs"].strip() == "1"
                limits = backend.exec_argv(
                    ["cat", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/pids.max"]
                )
                assert limits.exit_code == 0
                assert limits.stdout.splitlines() == [str(2 * 1024 * 1024 * 1024), "64"]
                assert any("no-new-privileges" in value for value in policy["SecurityOpt"])
                assert state["Config"]["User"] == "65532:65532"
                verified_policies.append(backend.container_name)
            except BaseException as exc:
                policy_failures.append(str(exc))
                backend.release()
                raise
            return backend

    with pytest.raises(ValueError, match="did not execute successfully"):
        run_replay_check(config, tmp_path / "failed-check", manager=ObservedManager())
    assert names
    assert verified_policies == names, policy_failures
    assert not (tmp_path / "failed-check/checks.json").exists()
    assert (tmp_path / "failed-check/replay-0/observations.json").is_file()
    for name in names:
        result = subprocess.run(["podman", "container", "exists", name], timeout=15, check=False)
        assert result.returncode == 1


@pytest.mark.skipif(
    not os.environ.get("BIO_BUNDLE_ANALYSIS_IMAGE")
    or not os.environ.get("BIO_BUNDLE_RETRIEVAL_IMAGE"),
    reason="requires both digest-pinned bundle images",
)
def test_real_images_replay_and_match_native_science(tmp_path):
    if os.environ.get("BIO_TOOL_BUNDLE_CONFIG"):
        from examples.bio.tool_bundle_config import load_tool_bundle

        original = Path(os.environ["BIO_TOOL_BUNDLE_CONFIG"])
        raw = load_tool_bundle(original).config.model_dump(mode="json")
        for group, fields in (
            ("foundation", ("response_matrix", "response_manifest", "pathway_profile")),
            ("retrieval", ("snapshot",)),
        ):
            for field in fields:
                raw[group][field]["path"] = str(original.parent / raw[group][field]["path"])
    else:
        raw = captured_config(tmp_path)
    raw["foundation"]["image"] = os.environ["BIO_BUNDLE_ANALYSIS_IMAGE"]
    raw["retrieval"]["image"] = os.environ["BIO_BUNDLE_RETRIEVAL_IMAGE"]
    path = tmp_path / "real-bundle.json"
    path.write_text(json.dumps(raw))
    report = run_replay_check(path, tmp_path / "evidence")
    assert report["status"] == "execution_replay_passed"
    assert_native_science(raw, tmp_path, report["tools"])


def assert_native_science(raw, root, results):
    """Do not call Apollo algorithms to compute the native reference values."""

    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    sc = pytest.importorskip("scanpy")
    stats = pytest.importorskip("scipy.stats")
    foundation = raw["foundation"]
    matrix = ad.read_h5ad(root / foundation["response_matrix"]["path"])
    profile = json.loads((root / foundation["pathway_profile"]["path"]).read_text())
    values = matrix.X.toarray() if hasattr(matrix.X, "toarray") else np.asarray(matrix.X)
    labels = np.asarray(matrix.obs[foundation["candidate_column"]].astype(str))
    candidates = raw["candidate_ids"]
    assert results["response_matrix_inspect"]["data"]["shape"] == list(matrix.shape)
    for row in results["feature_lookup"]["data"]["rows"]:
        assert row["feature_id"] in matrix.var_names
        assert row["status"] == "present"
        assert row["resolved_feature_id"] == row["feature_id"]
    for row in results["anndata_qc"]["data"]["rows"]:
        cells = values[labels == row["candidate_id"]]
        libraries = cells.sum(axis=1, dtype=np.float64)
        assert row["cell_count"] == len(cells)
        assert row["mean_library_size"] == pytest.approx(
            float(libraries.mean()), rel=1e-6, abs=1e-8
        )
        assert row["median_library_size"] == pytest.approx(
            float(np.median(libraries)), rel=1e-6, abs=1e-8
        )
        assert row["mean_detected_genes"] == pytest.approx(
            float((cells > 0).sum(axis=1).mean()), rel=1e-6, abs=1e-8
        )

    # Match the declared recipe, but call Scanpy directly instead of Apollo's analyzer.
    eligible = [candidate for candidate in candidates if (labels == candidate).sum() >= 3]
    positions = np.flatnonzero(np.isin(labels, eligible))
    controls = np.flatnonzero(labels == foundation["control_label"])
    native = ad.AnnData(X=np.vstack([values[positions], values[controls]]).astype(np.float32))
    native.var_names = matrix.var_names
    native.obs["group"] = list(labels[positions]) + ["__apollo_control__"] * len(controls)
    native.obs["group"] = native.obs["group"].astype("category")
    sc.pp.normalize_total(native, target_sum=10000)
    sc.pp.log1p(native)
    sc.tl.rank_genes_groups(
        native,
        groupby="group",
        groups=eligible,
        reference="__apollo_control__",
        method="wilcoxon",
        tie_correct=False,
    )
    ranked = native.uns["rank_genes_groups"]
    differential = results["differential_expression"]["data"]
    for row in differential["rows"]:
        candidate = row["candidate_id"]
        position = list(ranked["names"][candidate]).index(row["gene_id"])
        for actual, expected in (
            ("statistic", "scores"),
            ("effect_size", "logfoldchanges"),
            ("adjusted_p_value", "pvals_adj"),
        ):
            assert row[actual] == pytest.approx(
                float(ranked[expected][candidate][position]), rel=1e-6, abs=1e-8
            )

    enrichment = results["pathway_enrich"]["data"]
    for candidate in candidates:
        for direction in ("up", "down"):
            rows = [
                row
                for row in differential["rows"]
                if row["candidate_id"] == candidate and row["direction"] == direction
            ]
            rows.sort(
                key=lambda row: (
                    (-row["effect_size"] if direction == "up" else row["effect_size"]),
                    row["gene_id"],
                )
            )
            selected = [row["gene_id"] for row in rows[: profile["genes_per_direction"]]]
            pvalues, keys = [], []
            for pathway, genes in profile["gene_sets"].items():
                overlap = len(set(selected) & set(genes))
                if overlap >= profile["min_overlap"]:
                    keys.append(pathway)
                    pvalues.append(
                        stats.hypergeom.sf(
                            overlap - 1,
                            len(profile["universe_gene_ids"]),
                            len(genes),
                            len(selected),
                        )
                    )
            adjusted = (
                dict(zip(keys, stats.false_discovery_control(pvalues), strict=True)) if keys else {}
            )
            for row in enrichment["rows"]:
                if row["candidate_id"] == candidate and row["direction"] == direction:
                    assert row["adjusted_p_value"] == pytest.approx(
                        float(adjusted[row["pathway_id"]]), rel=1e-6, abs=1e-8
                    )
                    assert row["leading_edge_gene_ids"] == [
                        gene for gene in selected if gene in profile["gene_sets"][row["pathway_id"]]
                    ]

    snapshot = [
        json.loads(line)
        for line in (root / raw["retrieval"]["snapshot"]["path"]).read_text().splitlines()
        if line.strip()
    ]
    expected = []
    for candidate in candidates:
        for kind in ("literature", "gene"):
            matches = [
                row
                for row in snapshot
                if row["candidate_id"] == candidate and row["evidence_kind"] == kind
            ]
            expected.extend(
                sorted(matches, key=lambda row: (-row["retrieval_score"], row["record_id"]))[:2]
            )
    assert [row["record_id"] for row in results["bio_retrieve"]["data"]["rows"]] == [
        row["record_id"] for row in expected
    ]
