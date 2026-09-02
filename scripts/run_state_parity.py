"""Run one retained STATE native/Apollo parity case (#395).

This is a trusted coordinator script; it never changes the Agent-visible
``state_predict`` interface.  Run it on A100-2 with the STATE Python and the
repository root on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaapollo.common.execution.bio.state_model import load_state_model_binding
from alphaapollo.common.execution.bio.state_parity import (
    StateParityReport,
    compare_state_outputs,
    load_frozen_state_batch_manifest,
    run_state_native_predict,
    run_state_replay_infer,
)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True, type=Path)
    parser.add_argument("--source-h5ad", required=True, type=Path)
    parser.add_argument("--frozen-toml", required=True, type=Path)
    parser.add_argument("--config-yaml", required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    args = parser.parse_args()

    binding = load_state_model_binding(args.binding)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path, native_output = run_state_native_predict(
        binding=binding,
        source_h5ad=args.source_h5ad,
        frozen_toml=args.frozen_toml,
        config_yaml=args.config_yaml,
        gpus=(args.gpu,),
        output_dir=output_dir,
        timeout_s=args.timeout_s,
    )

    replay_outputs = []
    for run_index in (1, 2, 3):
        replay_outputs.append(
            run_state_replay_infer(
                binding=binding,
                source_h5ad=args.source_h5ad,
                batch_manifest=manifest_path,
                gpus=(args.gpu,),
                output_dir=output_dir,
                run_index=run_index,
                timeout_s=args.timeout_s,
            )
        )

    manifest = load_frozen_state_batch_manifest(manifest_path)
    comparison = compare_state_outputs(native_output, replay_outputs[0])
    replay_sha256s = tuple(_sha256(path) for path in replay_outputs)

    report = StateParityReport(
        schema_version=1,
        model_id=binding.model_id,
        model_spec_digest=binding.model_spec_digest,
        checkpoint_sha256=binding.checkpoint_sha256,
        image_reference=binding.image_reference,
        image_digest=binding.image_reference.rsplit("@", 1)[1],
        source_h5ad_sha256=manifest.source_h5ad_sha256,
        perturbation_axis_digest=manifest.perturbation_axis_digest,
        gene_axis_digest=manifest.gene_axis_digest,
        batch_manifest_sha256=_sha256(manifest_path),
        native_output_sha256=_sha256(native_output),
        apollo_output_sha256=replay_sha256s[0],
        apollo_replay_sha256s=replay_sha256s,
        identity_one_to_one=comparison["identity_one_to_one"],
        shared_identity_rows=comparison["shared_identity_rows"],
        native_rows=comparison["native_rows"],
        apollo_rows=comparison["apollo_rows"],
        byte_identical=comparison["byte_identical"],
        allclose_rtol_1e_4_atol_1e_5=comparison["allclose_rtol_1e_4_atol_1e_5"],
        max_abs_error=comparison.get("max_abs_error"),
        mae=comparison.get("mae"),
        rmse=comparison.get("rmse"),
        exact_element_fraction=comparison.get("exact_element_fraction"),
        disposition=comparison["disposition"],
        reason=comparison["reason"],
    )

    report_path = output_dir / "state-parity-report.json"
    report_path.write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.disposition == "Pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
