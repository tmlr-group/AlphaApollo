# Dataset preprocessing

The preprocessing package follows a flat, v2-style layout:

- `prepare_aime.py` owns AIME-specific row normalization.
- `prepare_custom_data.py` maps user-selected columns from local or Hub data.
- `core.py` owns stable identity, validation, public/private separation, and builds.
- `io.py` owns source loading, Parquet/JSON/JSONL I/O, manifests, and atomic commits.

## Prepare AIME

Parquet is the default output format. The dataset identity is always stated
explicitly, so no invocation silently picks a year:

```bash
python -m alphaapollo.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data
```

`--data-source` takes a Hub repo id or a local `.parquet`/`.jsonl`/`.json` path.
For a Hub source, the current commit is resolved and written to the manifest, so
a build always records exactly what it read without you having to look up a SHA.
Pass `--revision` to pin an older commit.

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
