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
- `perturbation_axis_digest`: SHA-256 of the ordered JSON array of perturbation
  keys loaded from the reviewed `pert_onehot_map.pt`.
- `gene_axis_digest`: SHA-256 of the ordered JSON array of `var_names` from the
  reviewed model input `input.h5ad`.
- `image_reference`: digest-pinned OCI reference produced by
  `examples/bio/build_vc_image_a100.sh`.

The loader computes `model_spec_digest` from the complete canonical model spec
and requires the runtime binding to reference that digest exactly.

## Current inventory

- `state-fewshot-k562.yaml`: reviewed K562 runtime binding.
