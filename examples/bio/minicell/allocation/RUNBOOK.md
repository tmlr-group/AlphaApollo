# Run and accept a Mini_Cell allocation study

This runbook takes an operator from retained inputs to a graded, auditable F/G/A/T
allocation study: install, prepare the pilot, run each stage to completion, grade
independently and check the acceptance gates. The study contract is described in
the [allocation README](README.md).

Run every command from the repository root on Linux.

| Entry point | Command |
| --- | --- |
| Executable pipeline | `python -m examples.bio.minicell.allocation.pipeline` |
| Independent grading | `python -m examples.bio.minicell.allocation.grade` |

## Scope: this is not an Agent-only versus Agent+STATE comparison

This runner does not implement an **Agent without STATE** arm:

- Its A arm already uses STATE; its T arm also uses STATE and adds analysis/database
  tools.
- The coordinator's frozen mapper supplies final scores for every allocation arm.
  Comparing the Agent's own predictions with and without STATE evidence is a
  different experiment.
- The 60-task pilot and 600-task main matrix are counts for this allocation design,
  not a two-arm task index.
- Tool ablation is an optional separate study; it is excluded from the default
  execution and acceptance flow below.

Do not launch the matrix below as a two-arm comparison. For that experiment, see
[Agent versus Agent+STATE](../../agent_state_comparison/README.md). The
[small test subset](../../subsets/README.md) supplies fixed real gene lists, two
data-preparation YAMLs and a measured-Parquet export command for a smaller two-arm
test (ten K562 tasks; forty tasks over four contexts).

## 1. Obtain the inputs and execution access

Obtain the retained input package from the study owner before preparation. The
repository does not contain the cell files, historical bundle or protected TEST
data. The owner must supply:

- a team-accessible package location and its file/hash inventory;
- an available analysis image;
- the provider endpoint and identity.

These locations have not been verified for a second operator; confirm access before
preparation. Do not substitute generated cells or a newly fitted head when a retained
input is missing.

| Binding | Required content |
| --- | --- |
| `BIO_BANK_SOURCE` | Root with the pinned `manifest.json`, three `repetition-{0,1,2}/paired-state/blocks/` trees, prediction/reservation receipts, and their original H5AD artifact stores. There are 3,300 independent blocks. |
| `BIO_BANK_ASSETS` | Historical bundle's **`assets/` directory**: `axes.json`, `head.npz`, and all 50 `prompts/*.txt`. Its parent must also contain the historical `bank.npy`. |
| `BIO_TRAIN_PARQUET` | TRAIN-only Parquet: 67,650 rows, 1,353 perturbations × 50 Hallmarks; columns `pert`, `pheno`, `mean_diff`, `split-1`. |
| `BIO_HALLMARK_GMT` | Frozen `h.all.v2023.1.Hs.symbols.gmt`, SHA-256 `27e48f776cda235ad5b63acaecc3136853ee79c6447d883ce2b070a4d2d47b75`. |
| `BIO_ANALYSIS_IMAGE` | Locally available analysis image named as `image@sha256:<64 hex digits>`. The tools use rootless Podman. |
| `BIO_PROVIDER_IDENTITY` | Explicit service identity recorded in every provider receipt. |
| `BIO_RESPONSES_ENDPOINT` | Working HTTPS Responses-compatible endpoint for `gpt-6.1-sol`, high effort, streaming function calls and usage. |

`export-bank` checks:

- source-manifest SHA-256
  `e0ae01aab101b2acebf6a0ef747d2abd14eca59d850b74dac9fd893075433fd2`;
- head SHA-256 `7adb8677c746d176ba02f230995cb4a8b1025a57aefdb183aec02961f9ba742c`;
- equality with the six overlapping historical blocks;
- the original prompt hashes and TRAIN content. A matching filename alone is
  insufficient.

**Grader-only inputs.** The grader operator separately obtains `BIO_TEST_EFFECTS` and
`BIO_NATIVE_EVALUATOR`. Their hashes must match `examples/bio/minicell/freeze.json`.
Keep both files and grading outputs outside `BIO_RUN_ROOT`. Do not supply these
bindings or `grading.yaml` to the controller.

**Host.** Use a host with enough storage for the retained source and purchased-cell
artifacts. Replay needs no new STATE GPU inference. Preparation reads all retained
blocks and acquires live public database evidence. On a shared Slurm cluster, run
installation, preparation, controller, transport and grading inside a compute
allocation; use the login node only for SSH, light file management and Slurm job
submission/management.

## 2. Install and check the controller

Use a fresh checkout so that another experiment's source identity stays intact.
Python 3.11 and the controller data versions below are the locally validated stack. The
analysis image owns its separate analysis dependencies.

```bash
set -euo pipefail
git clone <alphaapollo-repo-url> allocation-checkout
cd allocation-checkout
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' \
  'numpy==1.26.4' 'pandas==2.2.3' 'anndata==0.10.9' \
  'h5py==3.16.0' 'pyarrow==24.0.0'
python -m pytest tests/integration/examples/bio/test_minicell_allocation.py \
  tests/integration/examples/bio/test_minicell_pipeline.py -q
```

- All focused tests must pass with the H5AD dependencies installed. A minimal
  `.[dev]` install skips H5AD replay tests; that result does not accept a Bio runtime.
- Do not combine this AnnData version with pandas 3's inferred string arrays.
- Record `git rev-parse HEAD` and `python -m pip freeze` with the experiment evidence.

Use the supplied analysis image, or build it on a host supporting rootless Podman:

```bash
bash examples/bio/build_analysis_image.sh
# Use the image name and digest printed by the builder, or the supplied image digest.
export BIO_ANALYSIS_IMAGE='localhost/alphaapollo-bio-analysis@sha256:<printed-digest>'
podman image inspect "$BIO_ANALYSIS_IMAGE"
```

Do not use a mutable tag in the study. Preparation checks the image binding;
successful real sandbox calls still need acceptance evidence.

## 3. Bind paths and prepare the pilot

Replace the example paths and service values below with the supplied inputs.

- Every input path, operator directory and run root must be absolute.
- Keep operator YAML, scripts and output outside the checkout's `examples/bio`,
  `config` and `alphaapollo` trees. The runner fingerprints those source trees,
  including the canonical domain, tool-binding and record owners.
- Recipes prepared against a different source inventory must be prepared again;
  their identity is not silently rewritten.

```bash
export BIO_CHECKOUT="$(pwd -P)"
export BIO_OPERATOR_ROOT='/absolute/path/to/allocation-operator'
export BIO_RUN_ROOT='/absolute/path/to/fresh-pilot-run'
export BIO_BANK_SOURCE='/absolute/path/to/retained-state-source'
export BIO_BANK_ASSETS='/absolute/path/to/historical-bundle/assets'
export BIO_TRAIN_PARQUET='/absolute/path/to/train-only.parquet'
export BIO_HALLMARK_GMT='/absolute/path/to/h.all.v2023.1.Hs.symbols.gmt'
export BIO_PROVIDER_IDENTITY='<supplied-service-identity>'
export BIO_RESPONSES_ENDPOINT='https://<supplied-service>/responses'
mkdir -p "$BIO_OPERATOR_ROOT"
cp examples/bio/minicell/allocation/pilot.study.yaml "$BIO_OPERATOR_ROOT/pilot.yaml"
export BIO_STUDY_CONFIG="$BIO_OPERATOR_ROOT/pilot.yaml"
git rev-parse HEAD > "$BIO_OPERATOR_ROOT/checkout.txt"
python -m pip freeze > "$BIO_OPERATOR_ROOT/controller-packages.txt"
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" validate
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" prepare
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" check
```

| Action | Effect |
| --- | --- |
| `validate` | Checks schema/import identity |
| `prepare` | Exports the bank, selects five phenotypes from TRAIN variance, freezes database acquisition, and writes `recipe.lock.json`, `resolved-run.yaml` and `ready.json` |
| `check` | Verifies the bank, prompts, selection and offline query bindings |

Before continuing:

- Require `ready.json` to report 100 candidates, 50 phenotypes, zero new GPU calls
  and the admitted database list.
- Inspect `database-preparation.json` for coverage and exclusions. Report the sources
  actually admitted; HPA or KEGG being enabled in YAML does not establish admission.
- Confirm the study owner's pilot authorization before transport. The pilot recipe
  has a **40,000,000-token per-stage admission ceiling** and a 60,000-token
  per-request reservation. This is a local admission limit, not a provider billing
  cap or a cost forecast.

`study.yaml`'s 2,500,000-token example is a small acceptance ceiling, not a
full-matrix budget. Main and ablation require separate budget approval.

Freeze YAML, source, inputs and image once prepared; a changed identity requires a
fresh run root. Preparation creates no paid provider request and reads no TEST labels.

## 4. Run a stage to completion

Create this operator script outside the checkout. It drives the existing CLI. With
the recipe's `execution.task_limit: 1`, `run` alone stops after at most one newly
completed task or one pending request, so the script alternates `run` and
`transport` until the stage reports `complete`.

```bash
cat > "$BIO_OPERATOR_ROOT/run-stage.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
stage="${1:?usage: run-stage.sh pilot|main|ablation}"
case "$stage" in pilot|main|ablation) ;; *) exit 2 ;; esac
pipeline=(python -m examples.bio.minicell.allocation.pipeline
  --config "${BIO_STUDY_CONFIG:?set BIO_STUDY_CONFIG}" --stage "$stage")
env -u OPENAI_API_KEY "${pipeline[@]}" matrix
while :; do
  result="$(env -u OPENAI_API_KEY "${pipeline[@]}" run)"
  printf '%s\n' "$result"
  status="$(printf '%s\n' "$result" | env -u OPENAI_API_KEY python -c \
    'import json,sys; print(json.load(sys.stdin)["status"])')"
  case "$status" in
    awaiting_provider) "${pipeline[@]}" transport ;;
    task_limit) ;;
    complete) break ;;
    *) printf 'Unexpected status: %s\n' "$status" >&2; exit 1 ;;
  esac
done
env -u OPENAI_API_KEY "${pipeline[@]}" collect
env -u OPENAI_API_KEY "${pipeline[@]}" audit
SH
# Enter the key in the operator shell; only transport Python processes receive it.
read -rsp 'Provider API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
bash "$BIO_OPERATOR_ROOT/run-stage.sh" pilot
unset OPENAI_API_KEY
```

**Resuming.** Keep the activated environment, bindings and working directory, and
invoke the same script with the same stage/root. Sealed tasks and saved responses are
reused; successful re-entry must make no new provider or STATE purchase.

**Safety.** The script stops on exceptions. It never retries an uncertain paid request
or silently increases a token ceiling. Authentication headers and keys are not
written to provider transcripts. Protect the shell environment and evidence.

## 5. Run the existing allocation main matrix

After pilot acceptance, create a fresh full-study root and recipe. Set the approved
**per-stage** token ceiling before preparation. This example runs only the allocation
main matrix; it does not schedule tool ablation.

```bash
export BIO_RUN_ROOT='/absolute/path/to/fresh-full-study-run'
export BIO_STUDY_CONFIG="$BIO_OPERATOR_ROOT/full-study.yaml"
cp examples/bio/minicell/allocation/study.yaml "$BIO_STUDY_CONFIG"
export BIO_FULL_STAGE_TOKEN_LIMIT='<approved-integer-token-ceiling>'
python - <<'PY'
import os
from pathlib import Path
import yaml
path = Path(os.environ['BIO_STUDY_CONFIG'])
study = yaml.safe_load(path.read_text())
limit = int(os.environ['BIO_FULL_STAGE_TOKEN_LIMIT'])
if limit < study['planner']['max_request_tokens']:
    raise ValueError('approved ceiling is below one request reservation')
study['planner']['max_total_tokens'] = limit
path.write_text(yaml.safe_dump(study, sort_keys=False))
PY
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" validate
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" prepare
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.pipeline \
  --config "$BIO_STUDY_CONFIG" check
read -rsp 'Provider API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
bash "$BIO_OPERATOR_ROOT/run-stage.sh" main
unset OPENAI_API_KEY
```

- Pilot tasks are not reused.
- Tool ablation requires a separate study decision and budget. If explicitly
  scheduled, use the same full-study recipe/root/config identity and invoke
  `run-stage.sh ablation`; collection reuses the sealed main A/T tasks.
- Stop if a budget is exhausted. Raising a started queue's ceiling requires a
  recorded, explicit budget authorization; see `transport.usage`, the
  [budget procedure](README.md#provider-transport) and
  `test_transport_admission_and_saved_success`. Do not edit the frozen recipe or
  remove request receipts to bypass admission.

## 6. Grade with the independent operator

Transfer the complete evidence package to the grader operator, preserving its
recorded source paths. It includes source inputs, bank/cache, all episodes and
artifacts, provider queues, raw SSE and metadata, locks, configurations, command
receipts and collections. A summary JSON alone cannot pass the artifact audit.

The grader uses the same checkout/source revision, controller environment and
full-study root. Only the grader shell receives the protected bindings below:

```bash
export BIO_TEST_EFFECTS='/absolute/path/to/protected-test-effects.parquet'
export BIO_NATIVE_EVALUATOR='/absolute/path/to/pinned-native-evaluator.py'
export BIO_GRADING_OUTPUT='/absolute/path/to/fresh-independent-grades'
export BIO_GRADING_CONFIG="$BIO_CHECKOUT/examples/bio/minicell/allocation/grading.yaml"
env -u OPENAI_API_KEY python -m examples.bio.minicell.allocation.grade \
  --config "$BIO_GRADING_CONFIG" --stage main
```

- Require `status: graded` and `complete_tasks: 600` for the allocation main stage.
- Outputs under `BIO_GRADING_OUTPUT/main/` include `started.json`,
  `artifact-audit.json`, `per-task.csv`, `per-repeat.csv` and `report.json`.
- The grader audits receipts and pinned TEST/evaluator hashes before scoring. It
  rejects pilot, synthetic data, engineering acceptance profiles, incomplete matrices
  and previously started outputs.

## 7. Acceptance evidence for the existing allocation matrix

| Gate | Required evidence |
| --- | --- |
| Pilot | 60 sealed tasks: 5 TRAIN-selected Hallmarks × 3 repeats × F/G/A/T. `collect` reports 60 completed; `audit` reports 60 verified episodes. No TEST grading. |
| Main | 600 sealed tasks: 50 × 3 × F/G/A/T. Complete task index, 600 verified episodes, and a 600-task independent grade. |
| Optional tool ablation, only if separately requested | 300 new A_analysis/A_database tasks plus 300 sealed main A/T tasks. Collection reports 600 completed and 300 reused; audit verifies 600 episodes. Independent grade covers 600 tasks. This is not a completion gate for a two-arm Agent-only versus Agent+STATE experiment. |
| Per task | 100 finite candidate scores; ten closed allocation rounds; 11 logical STATE calls and 1,200 logical target cells; no candidate above 88 cells; mapper parity at `atol=1e-12`, `rtol=0`. Inspect `predictions.json`, `ledger.json`, `journal.json` and sealed receipts. |
| Integrity/recovery | `pipeline audit` succeeds for hashes, purchased blobs and original provider streams. A second completed `run` returns `complete`, `newly_completed: 0`; queue usage and sealed task bytes stay unchanged. |
| Provider/cost | Retain per-stage `queue/usage.json` and `collection.costs.json`, known tokens, unknown attempts/reservations, provider failures and rejected tools. A clean completed run has zero unresolved provider attempts. Distinguish logical STATE cost from physical replay cost. |
| Tool coverage | Count successful and rejected analysis/database calls by arm from the actual tool receipts. Record admitted sources. Report zero optional calls if the model chose none. The separate `tool_integration_v1` engineering profile is excluded from study collection. |
| Metrics | Each grade has 1,200 per-task metric rows and 24 per-repeat rows. Report Recall at 5% budget and retrospective Recall at 20% FDR, repeat means/SD, paired contrasts and phenotype-bootstrap intervals from `report.json`. |

**Contrasts.** The allocation main contrasts are G−F, A−G and T−A. A separately
requested tool ablation adds analysis/database contrasts and T−A_analysis−A_database+A.
An Agent-without-STATE versus Agent+STATE contrast is absent from this runner and
cannot be obtained from its A/T comparison.

Accept complete, auditable measurements regardless of the sign of the Agent's gain.
Include costs, failures and actual tool use with the metric report. Earlier
engineering checks do not stand in for these matrix completion gates.

## Failure handling

| Symptom | Action |
| --- | --- |
| `started.json` exists without `response.json` | Preserve its failure and raw stream. Usage is unknown and its reservation remains charged. Inspect/reconcile the provider outcome; re-entry refuses automatic resubmission. |
| A valid settled response precedes a trailing reset, timeout or incomplete HTTP read | Transport saves the response and known usage. Stream metadata records `trailing_read_error`; the stored bytes remain available to the native audit. |
| A tool or artifact audit fails | Preserve ledger, journal, failure receipts and purchased blobs. Resolve the recorded failure before resuming. |
| Collection is partial | Inspect `collection-snapshots/`. It is not a grading input; rerun the controller to complete the declared task index. |
| Grading has started or fails | Inspect its `started.json` and output directory. Do not erase the receipt and rescore without an explicit review of the failure. |
