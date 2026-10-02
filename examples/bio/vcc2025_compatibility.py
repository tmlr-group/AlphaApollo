"""Fail-closed STATE output-axis compatibility check for the VCC experiment."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from alphaapollo.common.execution.bio.state_binding import STATE_MODEL_DIRECTORY


class CompatibilityError(RuntimeError):
    """Raised when the compatibility contract cannot be audited."""


@dataclass(frozen=True, slots=True)
class CompatibilityConfig:
    run_dir: Path
    state_image: str


@dataclass(frozen=True, slots=True)
class ProbeResult:
    argv: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str


ProbeRunner = Callable[[Sequence[str]], ProbeResult]

STATE_MODEL_DIR = STATE_MODEL_DIRECTORY
_PROBE_SCRIPT = """\
import hashlib,json,pickle,pathlib
p=pathlib.Path(MODEL_DIRECTORY)/'var_dims.pkl'
x=pickle.load(p.open('rb'))
genes=x.get('gene_names')
if not isinstance(genes,list) or not all(isinstance(g,str) for g in genes):
    raise TypeError('var_dims gene_names must be list[str]')
print(json.dumps({
    'input_dim':x.get('input_dim'),
    'gene_dim':x.get('gene_dim'),
    'hvg_dim':x.get('hvg_dim'),
    'output_dim':x.get('output_dim'),
    'gene_names':genes,
    'var_dims_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
},separators=(',',':')))
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_text(values: Sequence[str]) -> str:
    payload = "".join(f"{value}\n" for value in values).encode()
    return hashlib.sha256(payload).hexdigest()


def _default_runner(argv: Sequence[str]) -> ProbeResult:
    completed = subprocess.run(  # noqa: S603 - immutable image is validated below
        argv,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return ProbeResult(tuple(argv), completed.returncode, completed.stdout, completed.stderr)


def compare_gene_axes(expected: Sequence[str], actual: Sequence[str]) -> dict[str, object]:
    first_mismatch = next(
        (
            index
            for index, (expected_gene, actual_gene) in enumerate(
                zip(expected, actual, strict=False)
            )
            if expected_gene != actual_gene
        ),
        None,
    )
    if first_mismatch is None and len(expected) != len(actual):
        first_mismatch = min(len(expected), len(actual))
    return {
        "expected_count": len(expected),
        "actual_count": len(actual),
        "expected_ordered_identifiers_sha256": _sha256_text(expected),
        "actual_ordered_identifiers_sha256": _sha256_text(actual),
        "identical": list(expected) == list(actual),
        "first_mismatch_index": first_mismatch,
        "first_expected_gene": (
            expected[first_mismatch]
            if first_mismatch is not None and first_mismatch < len(expected)
            else None
        ),
        "first_actual_gene": (
            actual[first_mismatch]
            if first_mismatch is not None and first_mismatch < len(actual)
            else None
        ),
    }


def check_state_compatibility(
    config: CompatibilityConfig,
    *,
    runner: ProbeRunner = _default_runner,
) -> int:
    started_at = _utc_now()
    manifest_path = config.run_dir / "protocol/split_manifest.json"
    if "@sha256:" not in config.state_image:
        raise CompatibilityError("STATE image must use an immutable digest")
    try:
        split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_genes = split_manifest["gene_axis"]["ordered_identifiers"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise CompatibilityError("frozen split manifest is missing or invalid") from error
    if not isinstance(expected_genes, list) or not all(
        isinstance(gene, str) for gene in expected_genes
    ):
        raise CompatibilityError("official gene axis must be list[str]")

    script = "MODEL_DIRECTORY = " + repr(STATE_MODEL_DIR) + "\n" + _PROBE_SCRIPT
    argv = (
        "podman",
        "run",
        "--rm",
        "--network",
        "none",
        config.state_image,
        "python",
        "-c",
        script,
    )
    probe = runner(argv)
    blockers: list[str] = []
    model: dict[str, object] = {}
    comparison: dict[str, object] | None = None
    if probe.exit_code != 0:
        blockers.append("state_axis_probe_failed")
    else:
        try:
            raw_model = json.loads(probe.stdout)
            actual_genes = raw_model.pop("gene_names")
            if not isinstance(actual_genes, list) or not all(
                isinstance(gene, str) for gene in actual_genes
            ):
                raise TypeError
            model = raw_model
            model["gene_names_count"] = len(actual_genes)
            model["gene_names_sha256"] = _sha256_text(actual_genes)
            comparison = compare_gene_axes(expected_genes, actual_genes)
        except (KeyError, TypeError, json.JSONDecodeError):
            blockers.append("state_axis_probe_schema_invalid")
        else:
            if model.get("output_dim") != len(actual_genes):
                blockers.append("state_output_dim_metadata_inconsistent")
            if comparison["identical"] is not True:
                blockers.append("state_output_gene_axis_not_identical_to_vcc")

    completed_at = _utc_now()
    status = "compatible" if not blockers else "engineering_blocked"
    audit = {
        "schema_version": 1,
        "experiment_id": "vcc2025-frozen-vc-analog",
        "phase": "state_compatibility",
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "protected_response_values_accessed": False,
        "state_image": config.state_image,
        "state_model_dir": STATE_MODEL_DIR,
        "model_axis": model,
        "official_axis": {
            "count": len(expected_genes),
            "ordered_identifiers_sha256": _sha256_text(expected_genes),
            "source": str(manifest_path.resolve()),
        },
        "comparison": comparison,
        "blockers": blockers,
        "probe": {
            "argv": list(probe.argv),
            "exit_code": probe.exit_code,
            "stdout_sha256": hashlib.sha256(probe.stdout.encode()).hexdigest(),
            "stderr_sha256": hashlib.sha256(probe.stderr.encode()).hexdigest(),
            "stderr": probe.stderr.strip(),
        },
    }
    output_path = config.run_dir / "compatibility/state_output_axis_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    commands_path = config.run_dir / "commands.jsonl"
    with commands_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "phase": "state_compatibility",
                    "started_at": started_at,
                    "completed_at": completed_at,
                    "argv": sys.argv,
                    "exit_code": 0 if status == "compatible" else 2,
                },
                sort_keys=True,
            )
            + "\n"
        )
    return 0 if status == "compatible" else 2
