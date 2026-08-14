# Data Preprocessing

This package converts raw dataset sources into deterministic, validated, and versioned
task records.

## Pipeline

```text
acquire → decode → benchmark adaptation → validate → persist → export
```

## Structure

```text
data_preprocess/
├── acquire.py
├── decode.py
├── identity.py
├── records.py
├── cli.py
│
├── benchmarks/
│   ├── base.py
│   ├── registry.py
│   └── <benchmark>/
│       ├── adapter.py
│       └── snapshots/
│
├── validate/
│   ├── answers.py
│   └── records.py
│
├── persist/
│   └── store.py
│
└── export/
    ├── base.py
    ├── registry.py
    └── learning/
        ├── rl.py
        └── sft.py
```

## Responsibilities

### `acquire.py`

Locates packaged snapshots or explicitly supplied local source files.

### `decode.py`

Decodes supported source formats into raw records without interpreting dataset-specific
fields.

### `benchmarks/`

Maps source-specific records into the common `PreparedTask` schema.

- `base.py` defines the shared adapter contract.
- `registry.py` registers available benchmarks.
- `<benchmark>/adapter.py` owns field mapping and benchmark-specific semantics.
- `<benchmark>/snapshots/` stores pinned source snapshots.

### `records.py`

Defines the normalized public input, private ground truth, grading configuration,
identity, and lineage records.

### `identity.py`

Generates stable task identifiers, content digests, and builder versions.

### `validate/`

Validates normalized records, answers, public/private separation, and persisted
artifacts.

### `persist/`

Writes and reads deterministic dataset artifacts:

```text
public.jsonl
private.jsonl
manifest.json
```

### `export/`

Projects normalized records into consumer-specific schemas when required.

### `cli.py`

Provides commands for building, validating, inspecting, and exporting prepared
datasets.

## Adding a benchmark

1. Add an adapter under `benchmarks/<benchmark>/`.
2. Add or configure its approved source data.
3. Map every source record into `PreparedTask`.
4. Register the adapter in `benchmarks/registry.py`.
5. Add validation and determinism tests.
