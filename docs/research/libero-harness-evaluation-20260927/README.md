# LIBERO harness integration: evaluation evidence

Recorded on 2026-09-27. These are diagnostic host-runtime measurements using
AlphaApollo's Direct VLA workflow and the integrated evaluation harness.

## Which code produced which result?

| Measurement | Code / provenance | Coverage | Result |
| --- | --- | --- | --- |
| Frozen full LIBERO-Pro experiment (2026-09-26) | Uncommitted harness migration based on `95fa9c76`; exact 487-file source hashes in `full-pro-source-sha256.json` | 16 cells × 10 tasks × 50 states | 4,668/8,000 successes; 8,000 valid; 0 invalid |
| Adapter split regression (2026-09-27, before target-branch merge) | LIBERO backend module hashes in `adapter-subset-results.json` | 4 cells × tasks 0–1 × states 0–1 | 13/16 successes; 16 valid; 0 invalid |
| Post-merge inference regression (2026-09-27) | Code commit `c3d2767f`; 849 source/test files checked against the server copy | Same fixed 16-episode subset | 14/16 successes; 16 valid; 0 invalid |

The full experiment predates the subsequent contract fixes, recording split,
neutral-gripper fix, and merge of current action-capability/execution-accounting
contracts. Its score must not be attributed to the final PR tree. The subset
checks actual inference and execution after the split; it is too small to
establish score equivalence. Post-merge checks are recorded separately below.
No full standard-LIBERO score was measured in this session; standard LIBERO
coverage consists of real simulator and workflow tests.

## Frozen full LIBERO-Pro comparison

All cells use 500 unique episodes: task indices 0–9, initial-state indices 0–49.
Task success comes from the native success oracle. Invalid episodes are counted
separately; no episode retries were used. The published Environment perturbation
track is outside these 16 static asset cells.

The author reference is the [LIBERO-Pro README leaderboard](https://github.com/Zxy-MLlab/LIBERO-PRO#leaderboard),
recorded on 2026-09-26. The reference publishes rounded rates; original episode
counts and the exact author's OpenPI evaluation script are unavailable. The
16-cell mean below excludes Environment and original unperturbed cells.

| Suite | Success / valid | Ours | Official | Delta pp |
| --- | ---: | ---: | ---: | ---: |
| libero_goal_object | 442/500 | 88.4% | 97% | -8.6 |
| libero_goal_swap | 174/500 | 34.8% | 38% | -3.2 |
| libero_goal_lan | 482/500 | 96.4% | 97% | -0.6 |
| libero_goal_task | 103/500 | 20.6% | 0% | +20.6 |
| libero_spatial_object | 485/500 | 97.0% | 97% | +0.0 |
| libero_spatial_swap | 258/500 | 51.6% | 20% | +31.6 |
| libero_spatial_lan | 489/500 | 97.8% | 97% | +0.8 |
| libero_spatial_task | 259/500 | 51.8% | 1% | +50.8 |
| libero_10_object | 314/500 | 62.8% | 92% | -29.2 |
| libero_10_swap | 38/500 | 7.6% | 8% | -0.4 |
| libero_10_lan | 451/500 | 90.2% | 93% | -2.8 |
| libero_10_task | 76/500 | 15.2% | 1% | +14.2 |
| libero_object_object | 454/500 | 90.8% | 98% | -7.2 |
| libero_object_swap | 95/500 | 19.0% | 17% | +2.0 |
| libero_object_lan | 496/500 | 99.2% | 96% | +3.2 |
| libero_object_task | 52/500 | 10.4% | 1% | +9.4 |

The equal-weight 16-cell mean is **58.35%**, versus **53.3125%** for the matching
author reference cells (+5.0375 percentage points). This is a comparison of
reported measurements, not a claim of official reproduction.

### Comparison with the earlier native implementation

[Issue #463's completed OpenPI report](https://github.com/tmlr-group/AlphaApollo/issues/463#issuecomment-5595548006)
reports 1,051/4,000 successes (26.275%) across the eight Task/Swap cells. Our same
coverage gives 1,055/4,000 (26.375%): four additional successes, +0.100 percentage
points. The largest individual cell difference is 2.0 percentage points.
See `native-comparison.csv`. Historical counts are taken from the issue report;
the old per-episode files were not re-audited in this session. The issue does not
report the old native implementation's full 16-cell/8,000-episode score.

### Why this differs from the author leaderboard

- This integration uses the published BDDL instruction, normalized as the native
  parser normalizes case and whitespace. Standard OpenPI instead reads
  `task.language`. In Pro Task/Semantic cells those sources can disagree.
  Controlled prompt experiments support a causal effect for Task cells, but do
  not establish which prompt the author originally used.
- The historical native implementation already showed the large Task/Swap
  differences before this harness migration. Aggregate agreement with that
  native report supports continuity, not per-episode equivalence.
- The native historical runs used a fresh serial policy service per cell on
  A100. The full harness experiment used two resident shared policy services on
  RTX 3090; request ordering changes allocation of OpenPI's evolving JAX random
  stream. This factor has not been separated experimentally from GPU or prompt
  differences.
- Swap discrepancies remain unresolved. Do not attribute all discrepancies to
  language. The strict `task.language` variant has not been implemented or
  measured here; Semantic limitations would need to be documented with it.

## Settings and pinned inputs

| Input | Value |
| --- | --- |
| Evaluation profile | `liberopro_native_v1` |
| Harness | `5cf77e86884d3efa2a398c55343338dd6701c748` |
| LIBERO-Pro source | `13613f0cc90e3869b157d34f7a88e7d6041cd423` |
| Published asset snapshot | `c86fc3b8293185a6f373677018ff3e37f8391602` |
| Published asset-tree SHA256 | `a85649d768217f0c661e1dae255800d95781257ad933f4dd206f560f77ff49e1` |
| OpenPI | `15a9616a00943ada6c20a0f158e3adb39df2ccac` |
| Policy / checkpoint | `pi05_libero` / `gs://openpi-assets/checkpoints/pi05_libero` |
| Inference | JAX 0.5.3 on RTX 3090; official default RNG, no per-episode noise override |
| NumPy / simulator seed | 7 / 7; simulator seed applied at task-environment construction |
| Images | 256×256; rotate 180°; resize with pad to 224×224 |
| Settling | 10 actions `[0, 0, 0, 0, 0, 0, -1]` |
| Prediction / replan | 10 / 5 |
| Policy horizons | Spatial 220; Object 280; Goal 300; LIBERO-10 520 |
| Retry / resume | No invalid-episode retries; no partial-stream resume |

The checkpoint was previously checked against official GCS object sizes and
CRC32C. That external content audit is distinct from the model handshake, whose
checkpoint label remains operator supplied (`checkpoint_identity_verified: false`).
Host tests do not certify the container images. Raw private prepared payloads,
observations, videos, and model weights are retained outside Git.

## Adapter split inference regression

| Cell | Success / valid | Invalid | Model calls | Policy actions |
| --- | ---: | ---: | ---: | ---: |
| Spatial / Task | 2/4 | 0 | 133 | 658 |
| Object / Swap | 3/4 | 0 | 152 | 755 |
| Goal / Object | 4/4 | 0 | 87 | 425 |
| LIBERO-10 / Semantic | 4/4 | 0 | 212 | 1056 |
| Total | 13/16 | 0 | 584 | 2894 |

The three failures exhausted their policy horizons (220, 220, 280). There were
no model-call or action-attempt errors. All 16 scheduled identities appeared
exactly once; initial-state index matched rollout index. Episode correctness,
companion results, and aggregated reports agreed. All four expected/observed
schedule digests matched. Nine backend-module hashes matched the workspace.
The four workflows exited with `DIAGNOSTIC_COMPLETE`, then the owned service
and evaluator processes were stopped. This run used one resident policy service
and serial cells. Its frozen public task schedule is `subset-schedule.json`.

## Reproduce with the current integration

See [the harness installation guide](../../environments/robotics-harness.md) for
pinned images, asset preparation, explicit GPU selection and source checks.
`full-pro-source-sha256.json` identifies the historical full-run tree; the recipe
below executes the current tree and therefore does not recreate that tree.

Start the pinned external OpenPI service using:

```bash
bash examples/robotics/services/serve_openpi_server.sh \
  --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --checkpoint-identity openpi-assets/pi05_libero \
  --host 127.0.0.1 --port 8000
```

Prepare each selected suite with the pinned asset snapshot, then evaluate via
`full-pro.yaml` or `subset.yaml` in this directory. Supply deployment, asset,
data and output paths as environment variables in the selected runtime:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
  --asset-root "$ALPHAAPOLLO_LIBEROPRO_ASSETS" --suite "$LIBEROPRO_SUITE" \
  --output-root "$PREPARED_ROOT" --dataset-version v2
export ALPHAAPOLLO_LIBERO_DATASET="$PREPARED_ROOT/$LIBEROPRO_SUITE/v2"
python -m alphaapollo.workflows.main \
  --config docs/research/libero-harness-evaluation-20260927/full-pro.yaml
```

For the small subset, set `LIBEROPRO_SUITE` to each of `libero_spatial_task`,
`libero_object_swap`, `libero_goal_object`, and `libero_10_lan`; use `subset.yaml`.
It selects task indices 0 and 1 and rollouts 0 and 1. Use separate output/artifact
roots per cell. Each task's initial-state stream is sequential within its cell.
The templates use concurrency 1. Reproducing the old full run's shared-service
request ordering requires its original scheduling trace, which is not included.

## Evidence files

Only public task identities, derived measurements and source hashes are included.
`full-pro-results.json` preserves the recorded rates and denominators;
`full-pro-results.csv` is the compact table. `adapter-subset-results.json` includes
per-episode derived counts and the nine checked source hashes.

## Post-merge validation

Code commit: `c3d2767f05eac0f029e01b40e7eddf4cecc1b0dd`, incorporating target
`demo/robotics` revision `c3dd6e196b8bc78abb444c2b07730f3a3ecf9408`.
All Python checks and inference below ran on the originally authorized RTX 3090
server under Python 3.11. No local tests or inference were run. The 849-file
source comparison normalizes CRLF to LF; catalog digests separately enforce
their exact bytes. See `post-merge-validation.json`.

| Check / command | Observed result |
| --- | --- |
| `uv tool run --from ruff==0.15.6 ruff check alphaapollo tests` | Passed |
| `uv tool run --from ruff==0.15.6 ruff format --check alphaapollo tests` | Passed; 736 files formatted |
| `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 python -m pytest -q tests/common/execution/robotics tests/data_preprocess/robotics/test_prepare_libero.py tests/data_preprocess/robotics/test_prepare_liberopro.py tests/reasoning/robotics/test_planning.py tests/reasoning/robotics/test_profile.py tests/installation/test_robotics_install.py tests/installation/test_robotics_verify.py tests/workflows/test_robotics_resources.py tests/workflows/test_robotics_evaluation.py tests/workflows/test_robotics_workflow_libero.py tests/examples/robotics/test_robotics_evaluation_runs.py tests/workflows/core/test_config.py` | 813 passed; 16 Pro checks skipped in standard-LIBERO interpreter |
| `ALPHAAPOLLO_RUN_LIBEROPRO_SMOKE=1 python -m pytest -q tests/common/execution/robotics/test_liberopro_runtime.py` | 16 passed in the separate Pro interpreter |
| `python -m alphaapollo._schema_export` | Passed; existing schema content unchanged |
| `python -m compileall -q alphaapollo tests` | Passed |
| Load `full-pro.yaml` / `subset.yaml` for each of the four selected cells with `load_run_config` | 8 configurations passed |
| Direct VLA + Pro through the submitted `full-pro.yaml`, narrowed to the frozen subset | 16 valid; 14 successes; 0 invalid; 579 model calls; 2,870 policy actions |
| `git diff --check` | Passed in the local workspace |
| Full repository pytest, Python 3.10/3.13, wheel build, actual container build / GPU image execution | Not run; checks were limited to the affected domains and the existing host runtime; Docker/Podman unavailable on the test server |

The post-merge subset cell results were Spatial/Task 3/4, Object/Swap 3/4,
Goal/Object 4/4 and LIBERO-10/Semantic 4/4. Both failures exhausted the policy
horizon. All scheduled identities, episode/result correctness and aggregated
counts agreed. The owned policy/evaluation processes stopped and both GPUs
returned to idle. Full details are in `post-merge-subset-results.json`.

This 14/16 result and the earlier 13/16 result are retained separately. The
experiments do not lock per-episode inference randomness or control all
upstream changes between the two trees; the one-success difference is not
evidence that this merge improved policy quality.

The first broader check attempt lacked the harness recipe checkout in the
source archive and exposed catalog newline conversion during archive creation,
plus two Ruff formatting issues. The verification copy was connected to the
existing pinned harness; `.gitattributes` now fixes catalog JSONL to LF. The
same test matrix then passed in full. Failed attempts were preserved outside
Git rather than removed from the record.

The subset template also requires `LIBEROPRO_TASK_0` and `LIBEROPRO_TASK_1`:
set them to the complete Task UIDs for the chosen suite in `subset-schedule.json`.
Set `LIBEROPRO_RUN_ID` to a unique identifier for each cell/run.
