# AlphaApollo demo Workbench

This directory is the maintained UI for public AlphaApollo demos. BIO, VLA,
and MATH use one three-block interface while retaining domain-owned run lists:

1. task description, workflow, and loop summary;
2. step media or animation synchronized with the LLM trajectory;
3. detailed proposals and measured statistics for every step.

The checked-in bundles are curated, read-only demonstration artifacts. They do
not include model weights, private preparation data, hidden labels, or raw
training outputs.

## Run

From the repository root:

```bash
python demo/serve.py
```

Open <http://127.0.0.1:7862/>. The bundled data is used by default; pass
`--bio-runs`, `--vla-bundle`, or `--math-data` to inspect a newer compatible
recording. The bundled MATH page includes Steiner networks, warehouse MAPF,
mesh repair, and job-shop scheduling.

## Ownership

- `ui/` owns the HTTP server, shared layout, and browser assets.
- `adapters/` validates and projects each domain's recorded schema.
- `bundles/` contains only the public artifacts required by the viewer.

Producers remain domain-specific. New runs should be normalized into these
contracts instead of adding a second frontend.
