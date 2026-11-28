# Bundled demo data

This directory contains the smallest recorded fixtures needed to open the
unified MATH and BIO workbench, plus the optional VLA domain, without access to
experiment machines.

| Domain | Fixture | Included data |
| --- | --- | --- |
| BIO | `bio/apollo-bio-gene-demo-gpt56-issue252-aligned/` | Curated run manifest with task, workflow, loop, proposal, and metric records. |
| VLA (optional) | `vla/exp002/` | Four curated case manifests and their agentic/direct comparison videos; may be absent from distributions. |
| MATH | `math/steiner-scale/` | Euclidean Steiner replay with explicit 2D/3D networks. |
| MATH | `math/warehouse-mapf/` | Warehouse MAPF replay with moving robots and collision metrics. |
| MATH | `math/non-obtuse-mesh/` | Delaunay mesh-repair replay with measured wide triangles. |
| MATH | `math/jobshop/` | Flexible job-shop replay with machine assignments and makespan. |
| MATH | `math/cgal-remeshing/` | CGAL 6.1.1 remeshing replay with bounded strategies, measured candidates, invariant rejection, and rollback. |
| MATH | `math/matlab-topology/` | MATLAB-backed structural topology optimization replay produced by a real `gpt-5.6-sol` run. |
| MATH | `math/sage-spectral/` | SageMath-backed spectral network optimization replay produced by a real `gpt-5.6-sol` run. |
| MATH | `math/knot-simplification/` | Six model invocations with Regina tool evidence, five trusted certificate replays, and one visibly invalid round. |

The package intentionally excludes raw BIO datasets, model checkpoints,
training artifacts, and the full VLA source export. The VLA fixture is a
historical comparison trace for UI validation; its manifest notice remains the
authoritative description of the experiment status. It is optional: when the
`vla` root registered in `index.json` is missing, the server skips that domain
and hides VLA from the workbench navigation.

`index.json` is the only registry consumed by the default server. MATH declares
all recorded task paths there and names which one opens by default. Add a
new fixture beneath its domain directory and update that registry instead of
adding discovery rules to the UI.
