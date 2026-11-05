"""Fixed in-container STATE native/replay parity operation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

try:
    from alphaapollo.domains.bio.tools.state_image_identity import verify_state_image_identity
except ImportError:  # pragma: no cover - standalone in-container import
    from state_image_identity import verify_state_image_identity

_MODEL_DIR = Path("/models/state-model")
_CHECKPOINT = _MODEL_DIR / "checkpoints/best.ckpt"
_IDENTITY = Path("/opt/alphaapollo-bio/state-model-identity.json")
_PUBLIC_MAPPING = Path("/opt/alphaapollo-bio/state-public-mapping.json")
_WORKSPACE = Path("/workspace")
_OUTPUTS = _WORKSPACE / "outputs"
_NATIVE_RUN = _WORKSPACE / "native-run"
_SOURCE = _WORKSPACE / "inputs/source.h5ad"
_FROZEN_TOML = _WORKSPACE / "inputs/frozen.toml"
_CONFIG = _WORKSPACE / "inputs/config.yaml"
_ADAPTED_TOML = _OUTPUTS / "frozen.toml"
_MANIFEST = _OUTPUTS / "native-manifest.json"
_NATIVE_OUTPUT = _OUTPUTS / "native-adata-pred.h5ad"
_RUNTIME_EVIDENCE = _OUTPUTS / "runtime-evidence.json"
_STATE = "/opt/arc-state/bin/state"
_STATE_PYTHON = "/opt/arc-state/bin/python"
_H5AD_MEDIA_TYPE = "application/x-anndata+h5ad"
_JSON_MEDIA_TYPE = "application/json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_digests(request: Mapping[str, Any]) -> dict[str, str]:
    return {str(row["logical_name"]): str(row["sha256"]) for row in request["inputs"]}


def _require_string(arguments: Mapping[str, Any], name: str) -> str:
    value = arguments[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _arguments(request: Mapping[str, Any]) -> dict[str, Any]:
    arguments = request["arguments"]
    expected = {
        "model_id",
        "model_spec_digest",
        "checkpoint_sha256",
        "configuration_digest",
        "model_perturbation_axis_digest",
        "case_perturbation_axis_digest",
        "gene_axis_digest",
        "tool_contract_version",
        "input_type",
        "pert_col",
        "control_perturbation",
        "celltype_col",
        "batch_col",
        "replay_count",
    }
    if set(arguments) != expected:
        raise ValueError("state_parity arguments do not match the fixed contract")
    parsed = {name: _require_string(arguments, name) for name in expected - {"replay_count"}}
    if parsed["input_type"] not in {"X", "X_hvg"}:
        raise ValueError("input_type must be X or X_hvg")
    if parsed["tool_contract_version"] != "1":
        raise ValueError("unsupported STATE tool contract version")
    for name in (
        "model_spec_digest",
        "checkpoint_sha256",
        "configuration_digest",
        "model_perturbation_axis_digest",
        "case_perturbation_axis_digest",
        "gene_axis_digest",
    ):
        value = parsed[name]
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{name} must be a lowercase sha256 digest")
    replay_count = arguments["replay_count"]
    if isinstance(replay_count, bool) or replay_count != 3:
        raise ValueError("state_parity requires exactly three replay runs")
    parsed["replay_count"] = replay_count
    return parsed


def _verify_identity(arguments: Mapping[str, Any]) -> dict[str, Any]:
    identity = verify_state_image_identity(
        identity_path=_IDENTITY,
        mapping_path=_PUBLIC_MAPPING,
        model_dir=_MODEL_DIR,
    )
    spec = identity["model_spec"]
    expected = {
        "id": arguments["model_id"],
        "checkpoint_sha256": arguments["checkpoint_sha256"],
        "configuration_digest": arguments["configuration_digest"],
        "perturbation_axis_digest": arguments["model_perturbation_axis_digest"],
        "gene_axis_digest": arguments["gene_axis_digest"],
    }
    mismatches = [name for name, value in expected.items() if spec.get(name) != value]
    if identity["model_spec_digest"] != arguments["model_spec_digest"]:
        mismatches.append("model_spec_digest")
    if identity["tool_contract_version"] != arguments["tool_contract_version"]:
        mismatches.append("tool_contract_version")
    mapping = json.loads(_PUBLIC_MAPPING.read_text(encoding="utf-8"))
    if mapping.get("input_type") != arguments["input_type"]:
        mismatches.append("input_type")
    if mismatches:
        raise RuntimeError(f"STATE parity image identity mismatch: {sorted(set(mismatches))}")
    return identity


def _adapt_inputs() -> None:
    config = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config input must be a YAML mapping")
    config["name"] = "native-run"
    config["output_dir"] = str(_WORKSPACE)
    _NATIVE_RUN.mkdir(parents=True, exist_ok=True)
    (_NATIVE_RUN / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    text = _FROZEN_TOML.read_text(encoding="utf-8")
    rewritten = re.sub(
        r'(?m)^(\s*replogle\s*=\s*)"[^"]*"',
        rf'\1"{_SOURCE}"',
        text,
        count=1,
    )
    if str(_SOURCE) not in rewritten:
        raise ValueError("frozen TOML does not bind the staged replogle source")
    _ADAPTED_TOML.write_text(rewritten, encoding="utf-8")

    shutil.copy2(_MODEL_DIR / "data_module.torch", _NATIVE_RUN / "data_module.torch")
    (_NATIVE_RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    os.symlink(_CHECKPOINT, _NATIVE_RUN / "checkpoints/best.ckpt")
    rewrite = (
        "import torch; "
        f"p={str(_NATIVE_RUN / 'data_module.torch')!r}; "
        f"toml={str(_ADAPTED_TOML)!r}; "
        "d=torch.load(p,map_location='cpu',weights_only=False); "
        "d['toml_config_path']=toml; torch.save(d,p)"
    )
    subprocess.run([_STATE_PYTHON, "-c", rewrite], check=True, capture_output=True)


def _run(command: list[str], commands: list[dict[str, Any]]) -> None:
    started = time.monotonic()
    completed = subprocess.run(command, check=False, capture_output=True, text=False)
    commands.append(
        {
            "argv": command,
            "duration_ms": round((time.monotonic() - started) * 1000),
            "exit_code": completed.returncode,
        }
    )
    if completed.returncode != 0:
        detail = completed.stderr[-2000:].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"STATE parity command failed with exit {completed.returncode}: {detail}"
        )


def _validate_manifest(arguments: Mapping[str, Any], source_sha256: str) -> dict[str, Any]:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    checks = {
        "schema_version": 2,
        "source_h5ad_sha256": source_sha256,
        "gene_axis_digest": arguments["gene_axis_digest"],
        "input_type": arguments["input_type"],
        "perturbation_axis_digest": arguments["case_perturbation_axis_digest"],
    }
    mismatches = [name for name, expected in checks.items() if manifest.get(name) != expected]
    if mismatches:
        raise RuntimeError(f"native manifest identity mismatch: {mismatches}")
    return manifest


def _runtime() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "arc_state": importlib.metadata.version("arc-state"),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def run_state_parity(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Run native prediction and three manifest-bound replays in one sandbox."""

    arguments = _arguments(request)
    identity = _verify_identity(arguments)
    inputs = _input_digests(request)
    if set(inputs) != {"source", "frozen_toml", "config"}:
        raise RuntimeError("STATE parity staged inputs do not match the fixed contract")
    if inputs.get("source") != _sha256(_SOURCE):
        raise RuntimeError("staged source identity changed before parity execution")
    if inputs["config"] != arguments["configuration_digest"]:
        raise RuntimeError("staged config identity does not match the model binding")
    _OUTPUTS.mkdir(parents=True, exist_ok=True)
    _adapt_inputs()
    commands: list[dict[str, Any]] = []

    native_command = [
        _STATE,
        "tx",
        "predict",
        "--output-dir",
        str(_NATIVE_RUN),
        "--toml",
        str(_ADAPTED_TOML),
        "--checkpoint",
        "best.ckpt",
        "--profile",
        "anndata",
        "--predict-only",
        "--write-batch-manifest",
        str(_MANIFEST),
    ]
    _run(native_command, commands)
    generated_native = _NATIVE_RUN / "eval_best.ckpt/adata_pred.h5ad"
    shutil.copy2(generated_native, _NATIVE_OUTPUT)
    manifest = _validate_manifest(arguments, inputs["source"])

    replay_paths: list[Path] = []
    for index in range(1, 4):
        output = _OUTPUTS / f"apollo-adata-pred-{index}.h5ad"
        replay_paths.append(output)
        command = [
            _STATE,
            "tx",
            "infer",
            "--model-dir",
            str(_MODEL_DIR),
            "--checkpoint",
            str(_CHECKPOINT),
            "--adata",
            str(_SOURCE),
            "--pert-col",
            arguments["pert_col"],
            "--celltype-col",
            arguments["celltype_col"],
            "--batch-col",
            arguments["batch_col"],
            "--control-pert",
            arguments["control_perturbation"],
            "--batch-manifest",
            str(_MANIFEST),
            "--output",
            str(output),
            "--quiet",
        ]
        _run(command, commands)

    output_paths = [_MANIFEST, _NATIVE_OUTPUT, *replay_paths]
    output_sha256s = {path.name: _sha256(path) for path in output_paths}
    evidence = {
        "schema_version": 1,
        "model_identity": identity,
        "input_sha256s": inputs,
        "output_sha256s": output_sha256s,
        "manifest_batch_count": len(manifest["batches"]),
        "commands": commands,
        "runtime": _runtime(),
    }
    _RUNTIME_EVIDENCE.write_text(
        json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    output_sha256s[_RUNTIME_EVIDENCE.name] = _sha256(_RUNTIME_EVIDENCE)

    outputs = [
        {
            "logical_name": "manifest",
            "relative_path": "outputs/native-manifest.json",
            "media_type": _JSON_MEDIA_TYPE,
        },
        {
            "logical_name": "native",
            "relative_path": "outputs/native-adata-pred.h5ad",
            "media_type": _H5AD_MEDIA_TYPE,
        },
        *[
            {
                "logical_name": f"replay_{index}",
                "relative_path": f"outputs/apollo-adata-pred-{index}.h5ad",
                "media_type": _H5AD_MEDIA_TYPE,
            }
            for index in range(1, 4)
        ],
        {
            "logical_name": "runtime_evidence",
            "relative_path": "outputs/runtime-evidence.json",
            "media_type": _JSON_MEDIA_TYPE,
        },
    ]
    return {
        "data": {
            "model_spec_digest": arguments["model_spec_digest"],
            "input_type": arguments["input_type"],
            "replay_count": 3,
            "input_sha256s": inputs,
            "output_sha256s": output_sha256s,
            "commands": commands,
            "runtime": evidence["runtime"],
        },
        "outputs": outputs,
    }


__all__ = ["run_state_parity"]
