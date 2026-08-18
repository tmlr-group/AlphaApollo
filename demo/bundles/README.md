# Bundled demo data

This directory contains the smallest recorded fixtures needed to open the
unified BIO, VLA, and MATH workbench without access to experiment machines.

| Domain | Fixture | Included data |
| --- | --- | --- |
| BIO | `bio/apollo-bio-gene-demo-gpt56-issue252-aligned/` | Curated run manifest with task, workflow, loop, proposal, and metric records. |
| VLA | `vla/exp002/` | Four curated case manifests and their agentic/direct comparison videos. |
| MATH | `math/steiner-scale/` | Recorded replay payload with step proposals, evolving metrics, and plots. |

The package intentionally excludes raw BIO datasets, model checkpoints,
training artifacts, and the full VLA source export. The VLA fixture is a
historical comparison trace for UI validation; its manifest notice remains the
authoritative description of the experiment status.

`index.json` is the only registry consumed by the default server. Add a new
fixture beneath its domain directory and update the corresponding `default`
entry when changing what `python demo/serve.py` opens.
