# Dataset preprocessing compatibility

Canonical benchmark preparation, dataset I/O and formal data contracts now live
in `alphadiana.data_preprocess`. The matching Apollo modules are compatibility
forwards. Training preference rows and frozen-reference caches are owned by Hebe, with
matching Apollo compatibility entries. The descriptions below document
the retained behavior, not ownership of duplicate implementations.

Robot preparation uses `ALPHACORE_ROBOTICS_SOURCES`, falling back to the retained
`ALPHAAPOLLO_ROBOTICS_SOURCES` variable. Set an absolute checkout root explicitly
when migrating an existing Apollo workspace. With neither variable, the canonical
Diana preparer uses its own checkout default; the Apollo simulator runtime keeps
its historical Apollo `third_party` default. Packaged catalog/resource copies in
the legacy tree are compatibility snapshots; execution reads Diana resources.

The preprocessing package keeps general sources flat and groups robotics
sources by benchmark:

- `prepare_aime.py` owns AIME-specific row normalization.
- `prepare_custom_data.py` maps user-selected columns from local or Hub data.
- `robotics/prepare_libero.py` prepares immutable Tasks from a verified packaged catalog.
- `preference_dataset.py` owns offline preference rows, pair-preserving collation,
  and validation of frozen-reference cache metadata.
- `prepare_dpo_reference.py` computes the reference log-probability columns and
  writes the content-bound `*.refmeta.json` sidecar consumed by DPO training.
  The tokenizer fingerprint follows vocabulary, special-token, and chat-template
  semantics but ignores the local or Hub path from which equivalent files load.
- `robotics/prepare_libero.py` normalizes metadata-only LIBERO task records.
- `core.py` owns stable identity, validation, public/private separation, and builds.
- `io.py` owns source loading, Parquet/JSON/JSONL I/O, manifests, and atomic commits.
- `csv_records.py` validates CSV source headers and row widths for adapters,
  preserving quoted text without coupling source parsing to frozen prepared-data I/O.
- `math/task.py` owns immutable public benchmark tasks and JSON provenance.
  `math/prepare.py` loads/selects catalogs and exports public datasets, assets
  and manifests. Recipe configuration and `run.yaml` generation belong to
  `alphaapollo.workflows.prepare_math`; the former data-layer recipe CLI gives
  a migration error. Math loaders do not construct Workflow records.
- `bio/task_package.py` owns the frozen public discovery index and STATE
  compatibility report.
- `bio/perturbhd/` owns canonical PerturbHD source/split evidence, public and
  protected unit contracts, evaluator images, and the Ready-only freeze handoff.
  `conformance.py`, `source_and_splits.py`, `reconstruction.py`,
  `evaluator_image.py`, and `freeze.py` read as the offline pipeline;
  `dataloader.py` and `evaluator.py` own the narrow runtime handoff.
- `bio/prepare_gene_discovery.py` owns Replogle/PerturbHD normalization and
  post-inference calibration; it does not start STATE, run an Agent workflow,
  or render results. Frozen STATE process execution lives in
  `common/execution/bio/state.py`.

## Prepare AIME

Parquet is the default output format. The dataset identity is always stated
explicitly, so no invocation silently picks a year:

```bash
python -m alphadiana.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data
```

`--data-source` takes a Hub repo id or a local `.parquet`/`.jsonl`/`.json` path.
For a Hub source, the current commit is resolved and written to the manifest, so
a build always records exactly what it read without you having to look up a SHA.
Pass `--revision` to pin an older commit. A local source is fingerprinted by its
content and has no commit, so `--revision` is refused there rather than recorded
as provenance the build does not have.

Choose another output format when needed:

```bash
python -m alphadiana.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 --dataset-name aime2026_30 --format jsonl
python -m alphadiana.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 --dataset-name aime2026_30 --format json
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
revision, build fingerprint, row counts, file digests, and the two schema
versions the build was written under.

Existing outputs are reused only when the manifest's build fingerprint matches.
The fingerprint covers the source and generic build request; benchmark preparers
also pass result-affecting build options such as suite and environment version.
Use `--if-exists refresh` to rebuild or `--if-exists error` to fail whenever the
target directory exists.

## Which preparer do I want?

All preparers run the same build pipeline in `core.py` and produce the same
directory layout, manifest, and public/private split. They differ in one thing
only: how a raw row becomes a `PreparedExample`.

- `prepare_aime.py` has AIME's row conventions compiled into it. It discovers
  the statement column among `problem`/`question`/`statement`, the answer among
  `answer`/`solution`, and the id among `id`/`problem_idx`/`problem_id`/
  `source_record_id`; it enforces that the answer is an integer in `[0, 999]`
  and normalizes it to a digit string; it sets `answer_type="integer"` and
  `grader_id="integer_answer"`; it derives `year`, forwards a per-row `url` as
  `source_uri`, and sweeps every unmapped column into `extra`. You tell it which
  dataset to build, not how to read a row.
- `prepare_custom_data.py` knows nothing about your data. You state the column
  mapping (`--question-key`, `--answer-key`, `--id-key`), which columns to keep
  as metadata (`--metadata-keys`), and how answers should be graded
  (`--grader-id`). Everything is a string answer with `answer_type="string"`,
  and only the columns you name are carried over.
- `robotics/prepare_libero.py` validates the packaged harness task catalog and
  generates one row per Task. Initial States are selected from rollout ordinals
  at runtime; the preparer never imports or starts a Simulator.

Rule of thumb: reach for `prepare_aime` for an AIME-shaped, integer-answer math
dataset from a known layout. Reach for `prepare_custom_data` for anything else,
including AIME-like data whose answers are not integers in `[0, 999]` or whose
columns you want to select explicitly. Reach for `robotics.prepare_libero` to
prepare one of the five supported registry partitions from the pinned catalog.

## RoboCasa365 preparation

`alphaapollo.data_preprocess.robotics.prepare_robocasa` prepares one row per
official target50 task from the small packaged registry catalog. Scene sampling
belongs to the official Gym reset at runtime; preparation needs no simulator,
assets or GPU. The Direct and Agent recipes share the OpenPI profile. Legacy
fixed-scene datasets must be regenerated. See
[the source and preparation guide](robotics/UPSTREAM.md) for pins and commands.

## Prepare LIBERO task metadata

Preparation has one formal source and one public path:

```text
packaged libero_task_catalog.jsonl + digest/pin sidecar
        │
        └── official task identity and Initial-State count
                │
                ▼
             prepare()
                │
                ▼
        immutable Task rows
                │
                ▼
       Prepared Dataset + manifest
```

Run it without a simulator checkout, import, or caller-selected revision:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --output-root ./data
```

The Python API is equivalent:

```python
from alphaapollo.data_preprocess.robotics.prepare_libero import prepare

prepared = prepare(
    suite="libero_spatial",
    output_root="./data",
)
```

Select one of `libero_spatial`, `libero_object`, `libero_goal`, `libero_90`, or
`libero_10`. `libero_90` defaults to a `train` split and the other partitions
default to `test`; `--splits` may override that single prepared split name.

The public projection contains the stable `task_uid` and official language in
`statement`. The private `env_payload` records `benchmark="libero"`, the actual
pinned `source_revision`, the required `environment_version`, and the official
Task/reset specification: `suite`, `task_order_index`, `task_index`, `task_name`,
`problem_folder`, `bddl_file`, `init_states_file`, and `initial_state_count`.
The Evaluation Profile expands rollout ordinals and owns horizons and settling.
Demonstrations are not part of the task catalog or prepared task identity.

The two version fields have different owners:

```text
catalog upstream pin ─────► source_revision
                            official simulator revision used by the image

Pinned source revision ──► environment_version
                            checked again at runtime preflight
```

`environment_version` is derived from the pinned source and cannot be relabeled
by a caller. The Evaluation Profile remains the authority for policy semantics;
backend preflight rejects any source/runtime conflict.

The catalog content hash and its harness/simulator pins are checked on every
preparation. Maintainers regenerate it from an explicit clean checkout with
`generate_libero_catalog`; ordinary users never initialize a simulator source.

License defaults are deliberately `unverified`. LIBERO's code license,
task/demonstration data license, and the license of a metadata export are
different claims, and upstream surfaces do not state them consistently. Use
`--dataset-license`, `--original-content-owner`, and
`--original-content-license` only when the selected source supports those
claims; see `robotics/UPSTREAM.md` for the evidence boundary.

LIBERO rows declare `grader_id="environment_success"`, which is an
environment-outcome scoring contract rather than a text grader. It must be
resolved from the terminal `EnvironmentTransition.success` by the robotics
integration path; registering a candidate/gold text grader under that name
would let model prose impersonate Simulator truth.

## Prepare LIBERO-Pro task metadata

LIBERO-Pro task order comes from the packaged catalog; its pinned simulator
checkout lives only in the harness image. Published task assets use the HF
revision below. The installer does not download the assets or create their
input manifest.

After installing AlphaApollo and the Hugging Face `hf` CLI, download the frozen
assets and generate the input metadata on a network-connected machine:

```bash
export LIBEROPRO_ASSET_ROOT="$PWD/data/liberopro-assets/c86fc3b8293185a6f373677018ff3e37f8391602"
hf download zhouxueyang/LIBERO-Pro \
  --repo-type dataset \
  --revision c86fc3b8293185a6f373677018ff3e37f8391602 \
  --include 'bddl_files/*' 'init_files/*' \
  --local-dir "$LIBEROPRO_ASSET_ROOT"

python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
  --asset-root "$LIBEROPRO_ASSET_ROOT" --prepare-assets
```

`--prepare-assets` checks downloaded files against the pinned HF tree before
writing `manifest.json` and `.cache/huggingface/trees/<revision>.json`. It never
loads initial-state pickles or imports the simulator. Each native cell present
locally must contain all of its published BDDL and initial-state files; a
complete subset of cells is supported for diagnostics. Repeating this command
revalidates the files and preserves a matching manifest. A conflicting manifest
is rejected rather than overwritten; use a separate snapshot directory when
changing the downloaded cell set.

For offline workers, transfer the entire asset directory, including `.cache/`.
The image builder checks each asset against the pinned tree and copies the tree
cache into the image. Build the Pro image as described in the
[environment guide](../../docs/guides/environments/robotics.md), then prepare one cell
inside it so Torch and the verified assets stay in the simulator environment:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env liberopro --root "$ROBOTICS_ROOT" -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
    --asset-root /opt/alphaapollo/liberopro-assets \
    --suite libero_goal_object \
    --output-root "$ROBOTICS_ROOT/data"
```

This emits 10 Task rows; the evaluator expands 50 ordered rollouts per Task. Repeat for the
16 combinations of `libero_goal`, `libero_spatial`, `libero_10`, `libero_object`
with `object`, `swap`, `lan`, `task` to prepare the complete 8,000-episode
`liberopro_native_v1` benchmark from 160 Task rows. The four `*_env` cells are unavailable and are
not part of its denominator. Preparation verifies both asset files before
loading initial states or parsing task instructions.

The input manifest lives in the HF asset root; it is distinct from the prepared
dataset's output `manifest.json`. Use the build directory printed by the
preparer as the prepared dataset location. The dedicated `liberopro` image binds
both the LIBERO config and backend asset root to its verified snapshot.

## Prepare custom data

Take an input file `questions.jsonl`:

```json
{"id": "geo-001", "question": "A circle has radius 5. What is its area?", "final_answer": "25\\pi", "topic": "geometry", "difficulty": "easy"}
{"id": "alg-002", "question": "Solve for x: 3x + 7 = 22.", "final_answer": "5", "topic": "algebra", "difficulty": "easy"}
{"id": "num-003", "question": "What is the remainder when 2^100 is divided by 7?", "final_answer": "2", "topic": "number_theory", "difficulty": "medium"}
```

Build it:

```bash
python -m alphaapollo.data_preprocess.prepare_custom_data \
  --data-source ./questions.jsonl \
  --question-key question \
  --answer-key final_answer \
  --id-key id \
  --metadata-keys topic,difficulty \
  --dataset-name geometry_drills \
  --domain math \
  --grader-id math_expression \
  --splits eval \
  --format jsonl \
  --output-root ./data
```

The command prints the build root and writes:

```text
data/geometry_drills/v1/
├── public/
│   └── eval.jsonl
├── private/
│   └── eval.jsonl
└── manifest.json
```

`public/eval.jsonl`, first row — model-visible only, no answer, no metadata:

```json
{"constraints":[],"domain":"math","group_id":null,"prompt":"","source_id":"geometry_drills","source_order":0,"source_record_id":"geo-001","split":"eval","statement":"A circle has radius 5. What is its area?","task_uid":"8dffc2d5a89e49775c0d5ebf31a6b8d2"}
```

`private/eval.jsonl`, same row — answer, grader, metadata, and provenance:

```json
{"answer":"25\\pi","answer_type":"string","builder_version":"1","dataset_license":"unverified","env_payload":"{}","extra":"{\"difficulty\":\"easy\",\"topic\":\"geometry\"}","grader_id":"math_expression","original_content_license":"unverified","original_content_owner":"unverified","raw_digest":"1a28681cb051d8c6011523d8131a5648e0aeeb116ffc2d1afd7a9e2d32f3e0d9","reference_solution":"","source_revision":"local","source_uri":"file:///abs/path/to/questions.jsonl","task_uid":"8dffc2d5a89e49775c0d5ebf31a6b8d2"}
```

`env_payload` and `extra` are stored as canonical JSON strings so the physical
column type never drifts between builds; `read_prepared()` decodes them back
into mappings. `source_uri` is the resolved absolute path of the local file, so
it differs per machine.

Read it back in Python:

```python
from alphaapollo.data_preprocess import read_prepared

examples = read_prepared("geometry_drills", "v1", "./data", split="eval")
print(examples[0].statement, examples[0].answer, examples[0].extra)
```

### Arguments

Required:

| Flag | Meaning |
| --- | --- |
| `--data-source` | Hub repo id (`owner/name`), a local `.parquet`/`.jsonl`/`.json` file, or a directory holding one `<split>.<ext>` file per requested split. |
| `--dataset-name` | Name the build is stored and referenced under; also the `source_id` hashed into `task_uid`. Stated for the same reason `prepare_aime` demands it: it selects the output directory, so a default would let two unrelated builds land on one path. |
| `--question-key` | Column holding the problem statement. Published as `statement`. |
| `--answer-key` | Column holding the gold answer. Kept private. |

Optional:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--id-key` | row position | Column holding a stable per-row id, published as `source_record_id` and hashed into `task_uid`. Strongly recommended: without it, ids are row positions, so reordering the source changes every `task_uid`. |
| `--metadata-keys` | none | Comma-separated columns copied verbatim into the private `extra` map. Values must be JSON-serializable. |
| `--output-root` | `$ALPHAAPOLLO_DATA_DIR` or `~/.alphaapollo/data_preprocess` | Root the build is written under. |
| `--dataset-version` | `v1` | Version directory under the name. |
| `--revision` | resolved | Pin a Hub commit. Refused for a local source, which is fingerprinted by content and has no commit to name. |
| `--splits` | `train` | Comma-separated split names to build. |
| `--format` | `parquet` | `parquet`, `jsonl`, or `json`. |
| `--if-exists` | `reuse` | `reuse`, `refresh`, or `error`. |
| `--domain` | `custom` | Public `domain` tag on every row, e.g. `math` or `code`. |
| `--grader-id` | `exact_match` | Private `grader_id` recorded on every row, naming the grader an evaluation run should score these answers with. Registered text graders: `exact_match`, `integer_answer`, `math_expression`. `environment_success` is registered too, but it is not a text grader: the execution backend's success predicate grades those rows at rollout, and the offline scorer refuses them with that explanation. Nothing validates arbitrary ids at build time, so a typo surfaces only when a run tries to grade. |
| `--dataset-license` | `unverified` | License recorded in the private provenance columns. |

### Refused combinations

A metadata key may not repeat a question, answer, or id column. The build is
refused before anything is read:

```text
ValueError: metadata_keys repeats protected columns: ['final_answer']
```

This exists because `extra` is a verbatim copy of the named columns. It is
private, so a repeated answer column would not leak, but it would silently store
the gold answer twice under two names and let a later `extra`-forwarding step
resurface it. Name the column once, in the role it belongs to.

The answer column may also not be reused as the question or the id column,
because both of those are published in the public row:

```text
ValueError: answer_key 'final_answer' is also used as ['id_key']; those columns are published in the public row and must not carry the answer
```

A `--revision` may not accompany a local `--data-source`. Both sides are named,
before the source is read:

```text
ValueError: revision '0000...' was given for the local source './questions.jsonl'; a local file has no Hub commit and is fingerprinted by its content, so recording the revision would claim provenance the build does not have
```

Finally, `--id-key` is required as soon as `--splits` names more than one split,
because the fallback id is the row's position *within its split* and would
collide across splits:

```text
ValueError: id_key is required when preparing more than one split; without it record ids fall back to per-split row positions, which collide across splits
```

Duplicate ids in the source are caught later by the build itself, as
`duplicate task_uid '<hash>'`.

## Row digests are evidence, file digests are enforced

A prepared build carries two kinds of SHA-256, and only one of them is checked.

| Digest | Covers | Verified? |
| --- | --- | --- |
| `manifest.json` → `splits.<split>.public_sha256` / `private_sha256` | The bytes of each written `public/` and `private/` split file | **Yes.** `open_dataset()` rehashes both files on every open and raises `prepared dataset digest mismatch for <path>` before returning. Every read path goes through it, so a truncated, corrupted, or hand-edited split file cannot be read silently. |
| private row column `raw_digest` | The canonical JSON of the single source row that example was normalized from | **No, deliberately.** Nothing in the codebase reads it back. |

`raw_digest` looks like a safeguard and is not one. It is written on every
private row and never verified, on purpose — do not "fix" that by adding a
check, and do not delete it as a dead field.

Automatic verification is impossible without re-fetching the source. A prepared
build keeps the digest but not the row it was computed from, so there is nothing
local to compare against; the only way to recompute it is to pull the upstream
data again, normalize it again, and hash it again — which is a rebuild. An
"integrity check" that rebuilds the dataset is just the rebuild, so there is no
cheap check available to add.

What the field is for is forensics after a suspicion, not prevention before one.
The failure it addresses is an upstream dataset silently editing rows while
keeping the same revision — the one case `source_revision`, `source_fingerprint`,
and `build_id` cannot catch, because all three would be unchanged. The workflow
is manual and deliberate:

1. Keep the existing build.
2. Rebuild the same dataset from the same revision into a different
   `--output-root` (or a new `--dataset-version`).
3. Diff the `raw_digest` column of the two private splits, joined on `task_uid`.
4. Every row whose digest differs is a row upstream changed, named exactly.

Without the column, step 4 could only report that some answer somewhere now
differs; with it, the changed source rows are identified directly. That is worth
the 64 bytes per row, which is why the field stays.

## Schema versions are recorded and enforced

A prepared build states two versions in `manifest.json`, and both are checked on
every read:

| Field | Describes | Checked by |
| --- | --- | --- |
| `schema_version` | The manifest's own field set | `read_manifest()`, before the file is parsed against the model |
| `row_schema_version` | The shape of the rows in `public/` and `private/` | `open_dataset()`, beside the file digests |

`build_id` already folds the row schema in, so bumping it does produce a
different fingerprint — but a reader holding a prepared directory learns that
only by recomputing the fingerprint from a source it no longer has. Recording
the version lets any open answer the question directly: do these rows match the
code about to read them?

A mismatch is refused, naming both versions:

```text
ValueError: prepared dataset /data/geometry_drills/v1 was written under row schema version 1, but this code reads row schema version 2; rebuild the dataset (prepare with if_exists='refresh')
```

Refusing is deliberate rather than adapting: there is no migration path, no
in-repository consumer pins a row schema, and `read_prepared()` is the only
reader. Rebuilding is cheap, and `--if-exists refresh` rebuilds over a stale
directory without opening it, so the refusal never blocks the fix it asks for.

A manifest written before `row_schema_version` existed is refused the same way,
by its `schema_version`. Such a build cannot say which row shape its files hold,
so nothing can establish that they match the current code; every dataset
prepared before this field existed must be rebuilt.

## Private extension fields

Two extension columns are written on every private row. Only the LIBERO
preparer fills one of them today; the rest leave both empty, but they are
reserved, not forgotten, so do not remove them while cleaning up dead fields. They survived the removal of `answer_space` and
`grader_params` because each has a named consumer.

| Field | For | Who would fill it | Who would read it | Today |
| --- | --- | --- | --- | --- |
| `env_payload` | Environment-private state: gold needed for in-loop RL reward, and the construction data an execution backend needs | A preparer for a dataset that needs in-loop environment state, such as `robotics/prepare_libero.py` | The Workflow private-sidecar loader; `DefaultEnvironment._gold_from_payload` is one consumer and reads `context.task_payload["answer"]` when a grader is configured, and the robotics integration layer is another, mapping the payload into its robot task contract rather than inferring the benchmark or simulator version from provenance fields | LIBERO fills it with explicit benchmark and environment-version fields plus the suite, BDDL, initial-state, and demonstration task spec. The other shipped preparers write `{}`. The transport is wired, but a run must explicitly point `dataset.task_payload_path` at one concrete private split file. |
| `reference_solution` | The worked gold derivation, as distinct from the final `answer` | A preparer for a dataset that ships solutions alongside answers | The SFT export, which skipped tasks whose reference solution was empty | Always `""`. That export has been removed, so nothing reads it. |

If you are building the training path, fill `env_payload` in the preparer's
normalizer and configure `dataset.task_payload_path` as the exact
`private/<split>.<suffix>` file. Private rows deliberately contain no `split`
column: the path selects the split, while `dataset.split` applies only to the
public input. The `direct` envelope decodes `env_payload` as an object and joins
it to public rows by the configured `id_key`; `task_payload_format` is needed
only when the sidecar format differs from the public file. The existing AIME
scored-evaluation path does not use this channel — it grades after the fact from
the private `answer` column and never configures a grader on the environment.

## Install

Install preprocessing dependencies with:

```bash
python -m pip install -e ".[data]"
```

## When the Hub is unreachable

A host that cannot reach `huggingface.co` fails with a bare
`ConnectionError: ... Network is unreachable`, which does not say what to do.
Point the client at a mirror instead:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

The mirror serves the same commits, so the resulting `build_id` is identical to
one built against the Hub directly — the fingerprint covers the source, revision,
splits, format, and builder version, not the route taken to fetch them.

Behind a SOCKS proxy, `huggingface_hub` also needs `pip install "httpx[socks]"`;
without it the failure names `socksio` rather than the proxy.
