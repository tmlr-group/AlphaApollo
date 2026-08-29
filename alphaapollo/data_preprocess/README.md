# Dataset preprocessing

The preprocessing package keeps general sources flat and groups robotics
sources by benchmark:

- `prepare_aime.py` owns AIME-specific row normalization.
- `prepare_custom_data.py` maps user-selected columns from local or Hub data.
- `robotics/prepare_libero.py` prepares Tasks and Initial States from an official LIBERO checkout.
- `preference_dataset.py` owns offline preference rows, pair-preserving collation,
  and validation of frozen-reference cache metadata.
- `prepare_dpo_reference.py` computes the reference log-probability columns and
  writes the content-bound `*.refmeta.json` sidecar consumed by DPO training.
  The tokenizer fingerprint follows vocabulary, special-token, and chat-template
  semantics but ignores the local or Hub path from which equivalent files load.
- `robotics/prepare_libero.py` normalizes metadata-only LIBERO task records.
- `robotics/prepare_liberopro.py` prepares the pinned LIBERO-Pro perturbation suites.
- `robotics/prepare_robocasa.py` builds the vendored RoboCasa365 task-suite
  snapshot into a prepared dataset with the scene triplet in `env_payload`.
- `core.py` owns stable identity, validation, public/private separation, and builds.
- `io.py` owns source loading, Parquet/JSON/JSONL I/O, manifests, and atomic commits.
- `bio/task_package.py` owns the frozen public discovery index and STATE
  compatibility report.
- `bio/prepare_gene_discovery.py` owns Replogle/PerturbHD normalization and
  post-inference calibration; it does not start STATE, run an Agent workflow,
  or render results. Frozen STATE process execution lives in
  `common/execution/bio/state.py`.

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
Pass `--revision` to pin an older commit. A local source is fingerprinted by its
content and has no commit, so `--revision` is refused there rather than recorded
as provenance the build does not have.

Choose another output format when needed:

```bash
python -m alphaapollo.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 --dataset-name aime2026_30 --format jsonl
python -m alphaapollo.data_preprocess.prepare_aime \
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
- `robotics/prepare_libero.py` reads the official LIBERO benchmark API and
  generates one row per Task and Initial State. Demonstration paths are optional
  provenance; the preparer never starts a Simulator or reads Demonstration
  trajectories.
- `robotics/prepare_liberopro.py` covers the 16 packaged LIBERO-Pro
  perturbation suites (`spatial`/`object`/`goal`/`10` crossed with
  `swap`/`task`/`lan`/`object`). Its metadata path validates rows against
  the exactly pinned package; `prepare_from_package()` generates canonical
  rows directly from that package without starting a simulator.

Rule of thumb: reach for `prepare_aime` for an AIME-shaped, integer-answer math
dataset from a known layout. Reach for `prepare_custom_data` for anything else,
including AIME-like data whose answers are not integers in `[0, 999]` or whose
columns you want to select explicitly. Reach for `robotics.prepare_libero` to
prepare one of the five supported registry partitions from an official LIBERO
checkout.
Reach for `robotics.prepare_liberopro` for the packaged LIBERO-Pro perturbation
suites; it deliberately excludes base LIBERO, historical experiment suites,
and dynamic `*_temp` registries.
`prepare_robocasa` is not a choice you make -- it builds the one vendored
RoboCasa task suite.

## Prepare LIBERO task metadata

AlphaApollo pins the official LIBERO repository at `third_party/libero`. Initialize
that source once from the repository root:

```bash
git submodule update --init --depth 1 third_party/libero
```

Preparation has one formal source and one public path:

```text
third_party/libero @ pinned revision
        │
        ├── official Task registry
        ├── BDDL and assets
        └── Initial States
                │
                ▼
             prepare()
                │
                ▼
      Task × Initial-State rows
                │
                ▼
       Prepared Dataset + manifest
```

Run it without a caller-selected checkout or revision:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root ./data
```

The Python API is equivalent:

```python
from alphaapollo.data_preprocess.robotics.prepare_libero import prepare

prepared = prepare(
    suite="libero_spatial",
    environment_version="libero-runtime-v1",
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
`problem_folder`, `bddl_file`, `init_states_file`, and `initial_state_index`. An
available `demonstration_path` is provenance only and does not affect row
identity.

The two version fields have different owners:

```text
third_party/libero HEAD ──► source_revision
                            actual Dataset source recorded by preparation

Evaluation Profile ───────► expected runtime / Simulator identity
                            checked against environment_version at formal preflight
```

`environment_version` does not select LIBERO files and cannot override the pinned
source. Dataset preparation records it because the shared robotics task schema
requires a runtime compatibility label; the Evaluation Profile remains the
execution-time authority. Backend/evaluator preflight must reject conflicts.

Tracked source changes and untracked files that can affect imports, BDDL,
Initial States, or assets are rejected. Optional runtime outputs that this
preparer does not read—such as downloaded Demonstration files under
`libero/datasets`, results, and videos—do not invalidate preparation.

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

`prepare_liberopro.py` uses the same shared public/private rows and manifest as
`prepare_libero.py`, but pins the executable identity to
`rpent-liberopro==0.1.1`. It supports exactly these packaged perturbations:

```text
libero_{spatial,object,goal,10}_{swap,task,lan,object}
```

For an existing metadata export, provide one task and initial-state selection
per row. The preparer validates suite identity, task fields, exact instruction
wording, package identity, and initial-state bounds against the installed pinned
package before publishing the build:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
  --data-source ./libero_goal_swap.jsonl \
  --suite libero_goal_swap \
  --output-root ./data
```

For the canonical path, generate rows directly from the package registry:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
  --from-installed-package \
  --suite libero_goal_swap \
  --task-order-index 0 \
  --output-root ./data
```

The Python entry point is `prepare_from_package()`. It creates one row per task
and initial-state index, records the exact package version as source revision,
and never starts MuJoCo or reads demonstration trajectories. Importing the
preparer itself does not import LIBERO-Pro; the optional package is loaded only
when a build actually needs to validate or generate rows, so an up-to-date
`--if-exists reuse` remains available without the simulator package installed.

The private payload contains `benchmark="liberopro"`,
`environment_version="rpent-liberopro==0.1.1"`, package distribution/version,
and the suite/task/BDDL/initial-state metadata. `LiberoBackend` executes that
payload directly: it resolves the `liberopro` label to the `rpent-liberopro`
package, refuses a LIBERO-Pro suite under `benchmark="libero"` and the reverse,
and cross-checks the declared package distribution and version at reset. An optional positive
`max_episode_steps` is accepted only when the caller states it. The preparer
does not infer caller-specific evaluation budgets, copy BDDL or initial-state
assets, generate checksums, or include case ids, evaluation seeds, Pi0.5 model
identity, Agent configuration, backend code, or runnable examples.

The fixed 16-suite allowlist excludes the five base LIBERO suites, older
trigger/OOD experiment registries, and dynamic `*_temp` suites. Expanding that
allowlist or accepting another package version requires a measured compatibility
change and builder-version bump rather than silently treating a future registry
as equivalent.

The published `0.1.1` wheel registers all 16 suites, but four task entries have
empty packaged initial-state sequences: `libero_spatial_task` indexes 3 and 7,
`libero_10_task` index 2, and `libero_10_object` index 4. Canonical preparation
fails closed when it reaches one of these tasks instead of silently omitting it;
metadata preparation can still build valid rows from the unaffected tasks in
those suites. A future package release must be measured before this exception
can be removed.

`rpent-liberopro` is intentionally not part of AlphaApollo's base or `data`
extras because it brings the full simulator dependency stack. Install the exact
package in the environment used to build LIBERO-Pro metadata. License and
provenance defaults remain `unverified`; see `robotics/UPSTREAM.md` before
asserting stronger claims.

## Prepare RoboCasa

RoboCasa tasks have no text answer: the simulator's success predicate decides
the outcome. `prepare_robocasa` therefore records a placeholder `answer`,
declares `grader_id="environment_success"`, and fills the reserved
`env_payload` column — the `(task_name, layout_id, style_id, scene_seed)`
scene triplet plus the task's official `max_episode_steps` budget that a
training-side loader needs to rebuild and bound the exact scene (see
[Private extension fields](#private-extension-fields)).

```bash
# build from the committed snapshot (370 tasks); the environment version is
# required and names the robocasa+robosuite checkout that sampled the scenes
python -m alphaapollo.data_preprocess.robotics.prepare_robocasa \
  --environment-version robocasa-921c9a5+robosuite-5ce6643

# or from a locally regenerated snapshot (requires the robocasa runtime)
python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot --output my.jsonl
python -m alphaapollo.data_preprocess.robotics.prepare_robocasa \
  --environment-version <robocasa-commit>+robosuite-<commit> --data-source my.jsonl

# verify the committed snapshot against the runtime (rebuilds every scene
# through the backend's exact factory call and refuses on any mismatch)
python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot --check
```

The private payload follows the robotics envelope contract:
`benchmark="robocasa"` and the required `environment_version` are named
envelope fields feeding `RobotTask.benchmark` and
`RobotTask.environment_version`, and everything else in the payload — the
`(task_name, layout_id, style_id, scene_seed)` triplet and
`max_episode_steps` — is backend task metadata. The backend refuses a scene whose sampled instruction differs
from the prepared one, so the version must be the checkout that generated
the rows — it is task identity, not provenance.

The snapshot rows are generated deterministically (generator seed 42, matching
the ENPIRE arXiv 2606.19980 matched-evaluation protocol) and instructions are
recorded from each built scene, so they embed the sampled object name. The
snapshot is an AlphaApollo-derived task-suite manifest, not the official
RoboCasa demonstration datasets (LeRobot trajectory data for VLA training,
out of scope for this slice). Per-task horizons come from the official
`dataset_registry` of the pinned checkout where the task has an entry; the
env constructor's default applies to the tasks without one, named together
with the protocol, seed, and upstream pins in
`robotics/snapshots/robocasa365_tasks.meta.json`. The prepared `env_payload`
carries each task's horizon as `max_episode_steps`, so episodes terminate on
the task's own budget instead of the env-wide constructor default. Three
instruction texts repeat across task pairs (CoffeeServeMug/PickPlaceCoffee,
ManipulateSinkFaucet/TurnOnSinkFaucet, MicrowavePressButton/TurnOnMicrowave):
upstream `ep_meta` wording collides while the success predicates differ, so the
`statement` alone does not distinguish those six rows — disambiguate by
`task_uid`/`env_payload`.

Regenerating the snapshot requires the robocasa runtime — a source install of
RoboCasa365 v1.0.1 with robosuite **master** (the 1.5.2 wheel lacks kwargs
robocasa calls) plus the ~10 GB kitchen assets; the exact pins, the
network-restricted install routes, and the asset mirror procedure are in
`robotics/UPSTREAM.md`. There is deliberately no pip extra for it: the
source install carries its own robosuite/mujoco/numpy pins, and an extra
naming those would install something that still cannot run the generator.
Preparation itself never starts a simulator, and `--limit` or a non-default
`--seed` must name its own `--output` rather than replace the committed
suite.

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
