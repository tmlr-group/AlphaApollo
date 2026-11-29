# Bio Examples

Run configs, launchers, container builders, and experiment guides for Apollo-Bio. Keep generated data, caches, and model artifacts outside Git.

## Documentation and Sub-Guides

- [docs/guides/bio/README.md](../../docs/guides/bio/README.md): full Bio documentation index (design, tools, PerturbHD freeze, resident STATE runtime, research protocol, knowledge graphs, and drug perturbation).
- [docs/domains/bio/eval_setting.md](../../docs/domains/bio/eval_setting.md): runnable profiles, Dev10 and full-test evaluation sets, and shared runtime settings.
- [agent_state_comparison/README.md](agent_state_comparison/README.md): API-backed Agent vs. Agent+STATE experiments (100 K562 or 400 four-cell official tasks).
- [subsets/README.md](subsets/README.md): deterministic small test subset exporter (10 K562 tasks or 40 four-context tasks, no model calls).
- [minicell/README.md](minicell/README.md): historical Mini_Cell frozen R/S/T replay and PerturbHD grading.
- [minicell/allocation/README.md](minicell/allocation/README.md) and [minicell/allocation/RUNBOOK.md](minicell/allocation/RUNBOOK.md): Mini_Cell allocation study runner and operator runbook.
- [minicell/baselines/README.md](minicell/baselines/README.md): independent Mini_Cell baselines (Random, Mean, GenePT Linear, PRESAGE).
- [arc_state_patch/README.md](arc_state_patch/README.md): `arc-state` 0.11.1 batch-manifest parity patch applied in the VC container build.

## Primary Run Configs

Configs live under `examples/bio/configs/`:

| Config | Entry Point | Description |
| --- | --- | --- |
| `frozen_ranking_k562.yaml` | `python -m examples.bio.frozen_ranking` | Frozen K562 3-split ranking with Pi 1.5.0 + Qwen/vLLM and separate `--grade-only` scoring |
| `gene_discovery.yaml` | `python -m examples.bio.run_gene_discovery` | Adaptive multi-round Gene Discovery with STATE inference, TRAIN Ridge calibration, and public DB retrieval |
| `gene_discovery_qwen.yaml` | `python -m examples.bio.run_gene_discovery` | Gene Discovery preset configured for native Pi + Qwen/vLLM (`pi_qwen_settings.json`, `pi_qwen_models.json`) |
| `gene_discovery_inference.yaml` | `python -m examples.bio.run_gene_discovery` | Split-manifest adaptive STATE inference without calibration, external DB lookup, or scoring |
| `research_protocol.yaml` | `python -m examples.bio.run_gene_discovery` | Evidence-checked multi-round hypothesis, allocation, and interpretation protocol |
| `agent_only.yaml`, `agent_only_qwen.yaml` | `python -m examples.bio.run_agent_only` | Single-session Agent-only ranking over public inputs (no STATE or evaluator access) |
| `tool_bundle_smoke.yaml` | `python -m examples.bio.tool_bundle_smoke` | Six-tool opt-in bundle config validation, two-run scientific replay, and model smoke |
| `diana_solver.yaml` | Diana `apollo` agent, or `execute_problem` with `environment_binding` | Solver-only native Apollo recipe for public PerturbHD inputs and caller-owned tools |
| `test-subset-k562.yaml`, `test-subset.yaml` | `python -m examples.bio.prepare_test_subset` | Small test subset split preparation for K562 (10 tasks) or four contexts (40 tasks) |

Packaged defaults and grader recipes live under `alphaapollo/configs/domains/bio/`.

## Environment setup

Start from an AlphaApollo checkout on Linux x86-64 with Git, Bash, Node.js/npm, and Python 3.10+ (`venv`; `requires-python` is the authority, and the optional `bio-graphrag` extra needs 3.11+). Exercised interpreters: 3.10 ([release startup](../../docs/domains/bio/release-startup.md)), 3.11 (Gene Discovery smoke run) and 3.12 ([Agent vs Agent+STATE](agent_state_comparison/README.md)). The STATE container runtime is separate: `prepare_public_state.sh` builds it with its own pinned Python 3.12. See [docs/INSTALL.md](../../docs/INSTALL.md) for installing the sibling packages from source; `install/setup.sh` takes them as locally built wheels (see [install/README.md](../../install/README.md)).

```bash
export BIO_WORK="$PWD/runs/bio/run-work"
mkdir -p "$BIO_WORK"
bash install/setup.sh \
  --alpha-wheelhouse /path/to/alpha/wheels \
  --venv "$BIO_WORK/venv" \
  --extras cli,evaluation,mcp,data-parquet,bio
source "$BIO_WORK/venv/bin/activate"
npm install -g @earendil-works/pi-coding-agent@1.5.0
```

For workflows that grade with Diana Bio contracts, also install the `alphadiana-bio` companion package (`alphadiana[bio]`) from [AlphaDiana](https://github.com/tmlr-group/AlphaDiana). For workflows that read or write released STATE H5AD files, keep pandas in the 2.2–2.3 series (2.2.3 and 2.3.3 have both been exercised) for basal H5AD string compatibility. The sibling package links above are the public release repositories; build their wheels from the revisions you are testing.

### Quick offline validation

Verify configuration loading and the offline editor without a dataset, GPU, or API key:

```bash
python -m examples.bio.workflow_settings --html bio-settings.html
python -m examples.bio.run_agent_only \
  --config examples/bio/configs/agent_only_qwen.yaml --validate-config
```

Run the synthetic frozen-ranking Pi smoke tests (local simulated endpoint, no credentials required). The `all-150` case runs every task; `one-episode` runs a single split-2 task through the subset path:

```bash
ALPHAAPOLLO_FROZEN_SMOKE=1 python -m pytest -q -s \
  tests/integration/examples/bio/test_frozen_ranking_bundle.py::test_generated_bundle_predicts_and_grades_with_pi
```

## Workflow settings editor

Generate the offline browser editor for the frozen K562, Gene Discovery, and Agent-only workflows:

```bash
python -m examples.bio.workflow_settings --html bio-settings.html
```

Invoke without `--html` to print the full field catalog. The editor defaults to native Pi 1.5.0 with a Qwen model served by an OpenAI-compatible vLLM endpoint (`BIO_PI_BASE_URL`, `POOL_API_KEY`) and exports a launcher YAML together with its referenced `settings.json` and `models.json` files. It also exposes Diana evaluation protocol settings (`experiment.grading`) and optional `pi_audit` / Diana Research export (`--export-audit`).

## Prepare public K562 inputs

Download the PerturbHD analysis archive and build split membership files (split JSONs contain no outcomes):

```bash
python -m examples.bio.agent_state_comparison.prepare_public_splits \
  --cache-root "$BIO_WORK/cache" --output-root "$BIO_WORK/splits"
export BIO_SPLIT_DIR="$BIO_WORK/splits/split-build/splits"
export BIO_ARCHIVE="$BIO_WORK/cache/downloads/analysis-data/analysis_data.zip"
```

For live STATE inference, install `uv`, rootless Podman 5 (exercised with 5.7.1 and 5.8.3; older major versions were not exercised), and NVIDIA container support through CDI (at least 10 GiB free for the image build, in a Podman storage location that is not on a full root filesystem — set `graphroot` in your `storage.conf` if needed). `prepare_public_state.sh` downloads the pinned K562 checkpoint, control H5AD and released TRAIN-prediction H5AD (read by Gene Discovery's `train_ridge` target scoring) from the [Arc Institute K562 release](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/main/README.md) according to [state-fewshot-k562-release.yaml](state-fewshot-k562-release.yaml) and builds a digest-pinned local VC image and binding:

```bash
bash examples/bio/prepare_public_state.sh "$BIO_WORK/state"
export BIO_STATE_MODEL_DIR="$BIO_WORK/state/model/fewshot/k562"
export BIO_STATE_MODEL_BINDING="$BIO_WORK/state/state-model-binding.yaml"
export BIO_GPU=0
```

### Host prerequisites for STATE containers

These checks are host-specific; adjust them to your site.

- Apollo runs sandboxed STATE calls in rootless Podman with `--read-only` and
  `--cap-drop all` through AlphaCore's Podman sandbox, which passes the CDI
  device `nvidia.com/gpu=all` and selects `$BIO_GPU` with `CUDA_VISIBLE_DEVICES`
  (other AlphaCore container paths request `nvidia.com/gpu=<index>`; check the
  form your run uses). Some NVIDIA CDI specifications run
  `nvidia-cdi-hook create-symlinks` / `update-ldcache` hooks that write into the
  container root filesystem; with `--read-only` they fail with
  `error executing hook ... nvidia-cdi-hook`. Verify with
  `podman run --rm --read-only --device nvidia.com/gpu=all -e CUDA_VISIBLE_DEVICES="$BIO_GPU" <image> nvidia-smi`
  (and the same with `--device "nvidia.com/gpu=$BIO_GPU"`)
  (or a CUDA import in the VC image). If it fails, use a CDI specification that
  does not need those hooks (for example, one generated with
  `nvidia-ctk cdi generate --disable-hook create-symlinks --disable-hook update-ldcache`
  whose library symlinks are provided as bind mounts), placed in a directory listed
  by `cdi_spec_dirs` in `containers.conf`.
- The STATE image build pulls a digest-pinned `docker.io/library/python` base,
  `prepare_public_state.sh` downloads model files from Hugging Face and the runtime
  from PyPI/PyTorch. Where those registries are unreachable or slow, configure a
  registry mirror in `registries.conf`, `HF_ENDPOINT`, and pip/uv index URLs
  (`PIP_INDEX_URL`, `UV_INDEX_URL`); digests and file hashes are still verified.
- Gene Discovery's live database tools call PubMed, Open Targets, STRING,
  UniProt, Reactome, GO, HPA and KEGG; the run writes `database-preflight.json`
  and drops the tool when no source is reachable.

## Run the frozen K562 ranking

Capture STATE and public database features, fit TRAIN-only mappers across splits 1–3, then validate and run `--predict-only` with `BIO_PI_BASE_URL` and `POOL_API_KEY` set:

```bash
python -m examples.bio.frozen_ranking.capture_state \
  --split-dir "$BIO_SPLIT_DIR" --model-dir "$BIO_STATE_MODEL_DIR" \
  --binding "$BIO_STATE_MODEL_BINDING" --gpu "$BIO_GPU" \
  --out "$BIO_WORK/state-features.npz"
python -m examples.bio.frozen_ranking.capture_database \
  --split-dir "$BIO_SPLIT_DIR" --out "$BIO_WORK/database"
python -m examples.bio.frozen_ranking.fit_public \
  --archive "$BIO_ARCHIVE" --split-dir "$BIO_SPLIT_DIR" \
  --state-features "$BIO_WORK/state-features.npz" \
  --database-features "$BIO_WORK/database/database-features.npz" \
  --out "$BIO_WORK/frozen-k562"

python -m examples.bio.frozen_ranking \
  --config "$BIO_WORK/frozen-k562/frozen-ranking.yaml" --validate-config
python -m examples.bio.frozen_ranking \
  --config "$BIO_WORK/frozen-k562/frozen-ranking.yaml" --predict-only
```

If `capture_database` is interrupted, rerun it with `--resume` and the same output directory. On the protected grader host, bind `evaluation.effects` (see [weighted-workflow.yaml](../../docs/domains/bio/references/weighted-workflow.yaml)) and run:

```bash
python -m examples.bio.frozen_ranking --config frozen-ranking-grader.yaml --grade-only
```

### One-episode smoke run

The default run is 3 splits x 50 Hallmarks = 150 Pi episodes. To run one episode, fit split-1 only and keep its first Hallmark. Split-1 has `database_weight: 0`, so it needs no `capture_database` run. STATE features are still required: every K562 split partitions the same 2,006 genes, and fitting reads TRAIN features, so `capture_state` has no smaller split-level input.

```bash
python -m examples.bio.frozen_ranking.fit_public \
  --archive "$BIO_ARCHIVE" --split-dir "$BIO_SPLIT_DIR" \
  --state-features "$BIO_WORK/state-features.npz" \
  --splits split-1 --max-hallmarks 1 \
  --out "$BIO_WORK/frozen-k562-smoke"
python -m examples.bio.frozen_ranking \
  --config "$BIO_WORK/frozen-k562-smoke/frozen-ranking.yaml" --validate-config
python -m examples.bio.frozen_ranking \
  --config "$BIO_WORK/frozen-k562-smoke/frozen-ranking.yaml" --predict-only
```

The generated launcher binds only the selected splits and records the selection in a `subset` block:

```yaml
subset:
  splits: [split-1]        # any of split-1, split-2, split-3
  max_hallmarks: 1         # first N of each split's sorted Hallmark axis, or:
  # hallmarks: [HALLMARK_APOPTOSIS]
```

To run a smoke episode from an existing full bundle, add the same `subset` block to its launcher. Prediction then runs only the selected tasks. Use `--splits split-2` or `split-3` with `--database-features` when the database path must be exercised. `build_bundle` accepts the same `--splits`, `--max-hallmarks` and `--hallmarks` flags.

A subset run writes `subset` to `resolved-config.json`, adds a `subset` block that lists the sealed Hallmarks and episode count to `prediction-seal.json`, and uses a `bio-k562-subset-` run ID. `--grade-only` grades only the sealed tasks. It refuses a grading configuration whose `subset` block differs from the sealed one. Hit labels are still built on the full official axis per Hallmark. The scorer shares one tie-breaking random stream across a split's Hallmarks in sorted order. A `max_hallmarks` prefix therefore scores as in the full run, but named `hallmarks` can change `recall_at_fdr` when scores tie. Treat subset results as smoke checks, not benchmark numbers.

## Supply caller-owned tools

[`diana_solver.yaml`](configs/diana_solver.yaml) is a solver-only native Apollo
recipe for the public `execute_problem` API. The caller owns the tool executor,
starts its provider, admits calls and retains any receipts needed by its evaluator.
Pass the binding explicitly:

```python
from pathlib import Path
from alphaapollo.execution import execute_problem, load_run_config, tool_environment_binding

binding = tool_environment_binding(
    executor,
    tool_specs=tool_specs,
    identity={"provider": "alphadiana.mcp_tool_session", "version": 1},
)
result = execute_problem(
    load_run_config(Path("examples/bio/configs/diana_solver.yaml")),
    task_id=task_id,
    problem=public_problem,
    output_dir=Path(output_dir),
    environment_binding=binding,
)
```

The caller supplies `executor`, `tool_specs`, `task_id`, `public_problem` and a new
`output_dir`. The identity must match the recipe; every role tool must be in the
supplied catalog. Tools run under the caller's isolation and the executor remains
caller-owned. Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for the configured endpoint.
This API example does not establish benchmark scoring eligibility.

## Evaluate through AlphaDiana

With coordinated Diana wheels containing the task-owned MCP adapter, Diana's
`apollo` agent supplies this binding and closes the task session before scoring.
Install the `alphadiana-bio` companion and Diana's `mcp-tools` extra. With the
endpoint variables above set, prepare a constructed task and run it locally:

```bash
python -m alphadiana.workflows.bio_example --prepare-only \
  --output "$BIO_WORK/diana" \
  --apollo-solver-config examples/bio/configs/diana_solver.yaml
alpha-eval run "$BIO_WORK/diana/apollo.yaml"
alpha-eval report "$BIO_WORK/diana/apollo-task/results"
```

The generated `apollo.yaml` binds `tool_session` to the constructed provider;
for real tasks, bind the operator's provider using Diana's
`docs/harnesses/apollo.md`. Every solver tool must be present in the task's
`mcp_tool_grants`. Diana checks the catalog, grants, schemas and call budget,
and its PerturbHD scorer requires the closed task-bound receipt. Native tools
and candidate extensions are refused. This in-process route does not provide
protected-holdout isolation, and a constructed task is not a benchmark result.

Historical Diana source `5aee6956ef877b8abeaf2935fae93ae91f1a90ae` lacks this
adapter and CLI flag. Its previously qualified wheel remains a separate
artifact; use the selected coordinated combination for the route above.

## Gene Discovery, VC Baseline, and Replay UI

Validate and launch adaptive Gene Discovery (set `BIO_PERTURBHD_DATASET_ID` to match the binding context, e.g., `replogle_k562_essential_full`):

```bash
BIO_PERTURBHD_DATASET_ID=replogle_k562_essential_full \
BIO_PERTURBHD_PARQUET=/path/to/replogle_k562_essential_full-h.all-all.pq \
python -m examples.bio.run_gene_discovery \
  --config examples/bio/configs/gene_discovery.yaml --validate-config
```

Remove `--validate-config` to execute, or switch to `gene_discovery_qwen.yaml` (native Pi + Qwen/vLLM), `gene_discovery_inference.yaml` (split-manifest only, no scoring), or `research_protocol.yaml` (see [perturbhd-and-state.md](../../docs/guides/bio/perturbhd-and-state.md#evidence-checked-state-research-rounds)).

Other launchers and utilities:

- **VC-only baseline**: `python -m examples.bio.run_vc_baseline --state-model-dir <dir> --perturbhd-parquet <pq> --out runs/bio/vc-baseline`
- **Shared replay UI**: `python examples/basic/replay/serve.py --bio-runs runs/bio` (or compatibility wrapper `python examples/bio/run_ui.py --runs runs/bio`)
- **Drug perturbation reliability smoke**: `python -m examples.bio.drug_perturbation_smoke --help`, `python -m examples.bio.run_tahoe_gpu_smoke --help`, and `python -m examples.bio.render_drug_gpu_run --help` (see [tool-catalog.md](../../docs/guides/bio/tool-catalog.md#13-drug-perturbation-task-and-chemistry-tools))

## Container Images and Smoke Checks

All Bio sandboxes require immutable `name@sha256:<digest>` image references (mutable tags are rejected) and run rootless with `--network=none` and a read-only root filesystem.

| Image | Builder | Smoke Check |
| --- | --- | --- |
| VC + analysis runtime | `examples/bio/build_vc_image.sh` (or `build_vc_image_a100.sh`) | `python -m examples.bio.state_sandbox_smoke`, `python -m examples.bio.response_matrix_sandbox_smoke` |
| Standalone analysis | `examples/bio/build_analysis_image.sh` | `python -m examples.bio.analysis_sandbox_smoke`, `python -m examples.bio.pathway_enrich_smoke` |
| Offline retrieval snapshot | `examples/bio/build_retrieval_image.sh` | `python -m examples.bio.tool_bundle_smoke --check-tools <bundle.yaml> --run-dir <dir>` |
| RDKit chemistry | `examples/bio/build_chemistry_image.sh` | `python -m examples.bio.drug_perturbation_smoke` |

See `state-fewshot-k562.example.yaml` for the STATE binding schema and `configs/tool_bundle_smoke.yaml` for the six-tool bundle configuration.
