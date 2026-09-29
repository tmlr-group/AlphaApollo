"""Fixed in-container STATE operation used by the canonical Bio entrypoint."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from .state_image_identity import state_expression_contract, verify_state_image_identity
except ImportError:  # pragma: no cover - standalone in-container import
    from state_image_identity import state_expression_contract, verify_state_image_identity

_MODEL_DIR = "/models/state-model"
_CHECKPOINT = f"{_MODEL_DIR}/checkpoints/best.ckpt"
_IDENTITY = "/opt/alphaapollo-bio/state-model-identity.json"
_PUBLIC_MAPPING = "/opt/alphaapollo-bio/state-public-mapping.json"
_OUTPUT = Path("/workspace/outputs/state-predicted.h5ad")
_OUTPUT_RELATIVE = "outputs/state-predicted.h5ad"
_OUTPUT_MEDIA_TYPE = "application/x-anndata+h5ad"


def _input_path(request: Mapping[str, Any], logical_name: str) -> str:
    for item in request["inputs"]:
        if item["logical_name"] == logical_name:
            return f"/workspace/{item['relative_path']}"
    raise ValueError(f"request has no {logical_name!r} input")


def _require_sha256_hex(value: object, *, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError(f"{field_name} must be 64 lowercase hexadecimal characters")
    return value


def _arguments(
    request: Mapping[str, Any],
) -> tuple[str, str, str, str, tuple[str, ...], int, str, str, str]:
    arguments = request["arguments"]
    expected = {
        "pert_col",
        "control_perturbation",
        "celltype_col",
        "batch_col",
        "candidate_ids",
        "seed",
        "expected_checkpoint_sha256",
        "expected_model_spec_digest",
        "tool_contract_version",
    }
    if set(arguments) != expected:
        raise ValueError("state_predict arguments do not match the fixed contract")
    strings = tuple(
        arguments[name]
        for name in ("pert_col", "control_perturbation", "celltype_col", "batch_col")
    )
    if any(not isinstance(value, str) or not value.strip() for value in strings):
        raise ValueError("STATE column and control bindings must be non-empty strings")
    seed = arguments["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("STATE inference seed must be a non-negative integer")
    expected_checkpoint_sha256 = _require_sha256_hex(
        arguments["expected_checkpoint_sha256"], field_name="expected_checkpoint_sha256"
    )
    expected_model_spec_digest = _require_sha256_hex(
        arguments["expected_model_spec_digest"], field_name="expected_model_spec_digest"
    )
    tool_contract_version = arguments["tool_contract_version"]
    if tool_contract_version != "1":
        raise ValueError("unsupported STATE tool contract version")
    candidate_ids = arguments["candidate_ids"]
    if (
        not isinstance(candidate_ids, Sequence)
        or isinstance(candidate_ids, (str, bytes))
        or not candidate_ids
        or any(not isinstance(item, str) or not item.strip() for item in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError("candidate_ids must be unique non-empty strings")
    return (
        arguments["pert_col"],
        arguments["control_perturbation"],
        arguments["celltype_col"],
        arguments["batch_col"],
        tuple(candidate_ids),
        seed,
        expected_checkpoint_sha256,
        expected_model_spec_digest,
        tool_contract_version,
    )


def _mean_effects(
    *, output: Path, pert_col: str, control: str, candidate_ids: tuple[str, ...]
) -> dict[str, float]:
    import anndata as ad
    import numpy as np

    adata = ad.read_h5ad(output, backed="r")
    try:
        if pert_col not in adata.obs:
            raise ValueError("STATE output is missing the bound perturbation column")
        labels = adata.obs[pert_col].astype(str).to_numpy()

        def mean_for(label: str):
            positions = np.flatnonzero(labels == label)
            if not len(positions):
                raise ValueError("STATE output is missing a requested population")
            return np.asarray(adata.X[positions].mean(axis=0)).reshape(-1)

        control_mean = mean_for(control)
        return {
            candidate_id: float(np.abs(mean_for(candidate_id) - control_mean).mean())
            for candidate_id in candidate_ids
        }
    finally:
        adata.file.close()


def _restore_gene_axis(
    output: Path, gene_axis: Sequence[str], *, expression_contract: Mapping[str, str] | None = None
) -> None:
    """Restore the verified checkpoint axis when native STATE drops column names."""
    import anndata as ad

    expected = list(gene_axis)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("STATE public gene axis must be non-empty and unique")
    matrix = ad.read_h5ad(output)
    actual = matrix.var_names.tolist()
    if actual != expected and (
        len(actual) != len(expected) or actual != [str(i) for i in range(len(expected))]
    ):
        raise ValueError("STATE output gene axis does not match the verified checkpoint")
    matrix.var_names = expected
    if not matrix.obs_names.is_unique:
        matrix.obs["source_obs_name"] = matrix.obs_names.astype(str)
        matrix.obs_names = [f"prediction_{i}" for i in range(matrix.n_obs)]
    if expression_contract is not None:
        matrix.uns["apollo_expression"] = dict(expression_contract)
    matrix.write_h5ad(output)


def _verify_baked_checkpoint(expected_checkpoint_sha256: str) -> None:
    import hashlib

    digest = hashlib.sha256()
    with open(_CHECKPOINT, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_checkpoint_sha256:
        raise RuntimeError(
            "STATE baked checkpoint digest mismatch: "
            f"expected {expected_checkpoint_sha256}, got {actual}"
        )


def run_state(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Run the one frozen STATE command and summarize effects inside the container."""

    (
        pert_col,
        control,
        celltype_col,
        batch_col,
        candidate_ids,
        seed,
        expected_checkpoint_sha256,
        expected_model_spec_digest,
        tool_contract_version,
    ) = _arguments(request)
    _verify_baked_checkpoint(expected_checkpoint_sha256)
    identity = verify_state_image_identity(
        identity_path=_IDENTITY,
        mapping_path=_PUBLIC_MAPPING,
        model_dir=_MODEL_DIR,
    )
    if identity["model_spec_digest"] != expected_model_spec_digest:
        raise RuntimeError("STATE request model spec does not match the baked image")
    if identity["tool_contract_version"] != tool_contract_version:
        raise RuntimeError("STATE request tool contract does not match the baked image")
    basal = _input_path(request, "basal")
    candidates = _input_path(request, "candidates")
    import anndata as ad
    import numpy as np

    mapping = json.loads(Path(_PUBLIC_MAPPING).read_text())
    expression_contract = state_expression_contract(identity["model_spec"], control=control)
    matrix = ad.read_h5ad(basal, backed="r")
    try:
        if matrix.var_names.tolist() != mapping["gene_axis"]:
            raise ValueError("basal gene axis does not match the verified checkpoint")
        values = matrix.X[:]
        if not np.isfinite(values.toarray() if hasattr(values, "toarray") else values).all():
            raise ValueError("basal expression must be finite")
        if dict(matrix.uns.get("apollo_expression", {})) != expression_contract:
            raise ValueError("basal expression identity is absent or incompatible")
        if celltype_col not in matrix.obs or set(
            matrix.obs[celltype_col].astype(str).str.casefold()
        ) != {expression_contract["cell_context"].casefold()}:
            raise ValueError("basal cell context does not match the verified checkpoint")
        if pert_col not in matrix.obs or set(matrix.obs[pert_col].astype(str)) != {control}:
            raise ValueError("basal input must contain only the declared control population")
    finally:
        matrix.file.close()
    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "state",
        "tx",
        "infer",
        "--model-dir",
        _MODEL_DIR,
        "--checkpoint",
        _CHECKPOINT,
        "--adata",
        basal,
        "--pert-col",
        pert_col,
        "--celltype-col",
        celltype_col,
        "--batch-col",
        batch_col,
        "--control-pert",
        control,
        "--tsv",
        candidates,
        "--output",
        str(_OUTPUT),
        "--seed",
        str(seed),
        "--quiet",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=False)
    if completed.returncode != 0:
        raise RuntimeError("STATE backend failed")
    _restore_gene_axis(_OUTPUT, mapping["gene_axis"], expression_contract=expression_contract)
    effects = _mean_effects(
        output=_OUTPUT,
        pert_col=pert_col,
        control=control,
        candidate_ids=candidate_ids,
    )
    return {
        "data": {
            "effects": effects,
            "effect_semantics": "mean absolute predicted change from control",
            "calibration": "uncalibrated",
            "model_spec_digest": expected_model_spec_digest,
            "tool_contract_version": tool_contract_version,
        },
        "outputs": [
            {
                "logical_name": "predicted",
                "relative_path": _OUTPUT_RELATIVE,
                "media_type": _OUTPUT_MEDIA_TYPE,
            }
        ],
    }
