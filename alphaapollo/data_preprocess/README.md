# Dataset preprocessing

The preprocessing package follows a flat, v2-style layout:

- `prepare_aime.py` owns AIME-specific row normalization.
- `prepare_custom_data.py` maps user-selected columns from local or Hub data.
- `core.py` owns stable identity, validation, public/private separation, and builds.
- `io.py` owns source loading, Parquet/JSON/JSONL I/O, manifests, and atomic commits.

## Prepare AIME

Parquet is the default output format:

```bash
python -m alphaapollo.data_preprocess.prepare_aime
```

The default source is `MathArena/aime_2026` pinned to a concrete Hub revision.
To use another Hub dataset, pass both `--data-source` and an exact `--revision`.
Local `.parquet`, `.jsonl`, and `.json` files do not require a revision.

Choose another output format when needed:

```bash
python -m alphaapollo.data_preprocess.prepare_aime --format jsonl
python -m alphaapollo.data_preprocess.prepare_aime --format json
```

Prepared data is written below `$ALPHAAPOLLO_DATA_DIR` when set, otherwise
`~/.alphaapollo/data_preprocess`:

```text
aime2026_30/v1/
├── public/
│   └── train.parquet
├── private/
│   └── train.parquet
└── manifest.json
```

Public files contain model-visible inputs only. Private files contain answers,
grader configuration, and source provenance. `manifest.json` records the source
revision, build fingerprint, row counts, and file digests.

Existing outputs are reused only when the manifest's build fingerprint matches.
Use `--if-exists refresh` to rebuild or `--if-exists error` to fail whenever the
target directory exists.

## Prepare custom data

```bash
python -m alphaapollo.data_preprocess.prepare_custom_data \
  --data-source ./questions.jsonl \
  --question-key question \
  --answer-key answer \
  --id-key id
```

Install preprocessing dependencies with:

```bash
python -m pip install -e ".[data]"
```
