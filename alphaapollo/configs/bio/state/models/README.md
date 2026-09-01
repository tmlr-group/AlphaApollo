# STATE model binding inventory

This directory contains one reviewed model/runtime binding YAML per runnable
STATE model.  A binding is trusted coordinator input; it is never exposed as an
Agent-callable model selector or checkpoint path.

## Digest definitions

- `checkpoint_sha256`: raw SHA-256 of `checkpoints/best.ckpt`.
- `configuration_digest`: raw SHA-256 of the reviewed `config.yaml`.
- `public_mapping_digest`: SHA-256 of the pinned public source manifest
  (`source-manifest.json`) that names the reviewed data revision and file
  hashes.
- `perturbation_axis_digest`: SHA-256 of the ordered perturbation keys loaded
  from the reviewed `pert_onehot_map.pt`, encoded as a compact JSON array
  (`json.dumps(keys, separators=(",", ":"), ensure_ascii=False)`) - the
  canonical encoding for every published binding.
- `gene_axis_digest`: SHA-256 of the ordered `var_names` from the reviewed model
  input `input.h5ad`, encoded with the same compact JSON array convention.
- `image_reference`: digest-pinned OCI reference produced by
  `examples/bio/build_vc_image_a100.sh`.

The loader computes `model_spec_digest` from the complete canonical model spec
and requires the runtime binding to reference that digest exactly.

## Current inventory

Eight reviewed model/runtime bindings (fewshot/zero-shot x k562/rpe1/hepg2/jurkat):

- `state-fewshot-k562.yaml`
- `state-fewshot-rpe1.yaml`
- `state-fewshot-hepg2.yaml`
- `state-fewshot-jurkat.yaml`
- `state-zeroshot-k562.yaml`
- `state-zeroshot-rpe1.yaml`
- `state-zeroshot-hepg2.yaml`
- `state-zeroshot-jurkat.yaml`

All eight share the reviewed public mapping digest (`source-manifest.json` at
revision `d790193bb2c93726541a75ca3fa873a92ed44da5`), seed `42`,
`perturbation_axis_digest` (identical ordered perturbation keys across every
checkpoint), `gene_axis_digest` (the 2,000 positional model input `var_names`),
`arc_state_version 0.11.1`, and the `non-commercial-research-only` license
disposition declared in each binding.

## Reproducibility

- Every digest in these bindings is regenerated from real on-disk assets by
  `scripts/generate_state_model_specs.py` (run with the STATE Python on the
  canonical A100-2 asset layout; output example: `/path/to/state-model-specs.json`).
- Images are built per checkpoint by `examples/bio/build_vc_image_a100.sh`
  (each digest-pinned image contains exactly one checkpoint at
  `/models/state-model`); the generic `examples/bio/build_vc_image.sh` path is
  parameterized identically.
- Exported image tarballs and their sha256 are produced by
  `examples/bio/export_vc_images_a100.sh`; load them elsewhere with
  `podman load -i <release>.tar`.
