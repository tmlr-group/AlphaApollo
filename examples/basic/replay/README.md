# AlphaApollo demo Workbench

The maintained replay UI for public AlphaApollo demos. It shows recorded MATH and
BIO runs (and an optional VLA domain) in one three-block interface, while each
domain keeps its own run list:

1. task description, workflow and loop summary;
2. step media or animation synchronized with the LLM trajectory;
3. detailed proposals and measured statistics for every step.

## Run

From the repository root:

```bash
python examples/basic/replay/serve.py
```

Open <http://127.0.0.1:7862/>. The bundled BIO and MATH data are used by default.

| Option | Effect |
| --- | --- |
| `--math-data PATH` | Open one compatible MATH replay instead of the registered task bundle. |
| `--bio-runs PATH` | Read BIO runs from another tree (default: `bundles/bio`). |
| `--vla-bundle PATH` | Show a compatible VLA recording (not included in this repository). |
| `--host`, `--port` | Bind address (default `127.0.0.1:7862`). |

A focused single-task CGAL page is described in
[`cgal-remeshing/README.md`](cgal-remeshing/README.md).

## What the bundles contain

The checked-in [bundles](bundles/README.md) are curated, read-only demonstration
artifacts. They do not include model weights, private preparation data, hidden
labels or raw training outputs.

### MATH

- Every iterative Math task in [`examples/math`](../../math/README.md) has a replay,
  including a CGAL 50,000-face remeshing replay; see
  [bundles/README.md](bundles/README.md) for the list.
- Each task opens with a real-world use case and compares the retained AlphaApollo
  solution with a Verifier-scored reference baseline. Baselines are labeled as
  references, not exact global optima.
- The CGAL canvas is a metric-driven diagnostic wireframe; the recorded Verifier
  values, statuses and retention decisions are the authoritative evidence.

### BIO

- Point `--bio-runs` at a tree containing both `demo_run.json` and
  `vc_baseline_run.json`.
- The adapter compares the Apollo accepted head with the newest baseline only when
  dataset, phenotype, split, candidate count, STATE checkpoint and PerturbHD
  revision all match.
- The UI reports `Apollo − baseline`; negative values stay visible rather than
  being described as improvement.
- The media panel renders the active proposal as a gene-perturbation → virtual-cell
  → pathway-response schematic. Gene names and calibrated effect values come from
  the recorded STATE evidence; the cell drawing is marked as a schematic, not
  microscopy or measured morphology.

### VLA (optional)

The server shows VLA only when a bundle with a `manifest.json` is available: either
the `vla` entry registered in `bundles/index.json` (skipped when its directory is
not present) or an explicit `--vla-bundle` path. Otherwise the VLA page and its
navigation entry are hidden and the workbench serves MATH and BIO only.

## Ownership

- `ui/` owns the HTTP server, shared layout and browser assets.
- `adapters/` validates and projects each domain's recorded schema.
- `bundles/` contains the public BIO and MATH artifacts used by the viewer.

Producers remain domain-specific. Normalize new runs into these contracts instead
of adding a second frontend.
