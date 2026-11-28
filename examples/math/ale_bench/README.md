# ALE-Bench adapter

This package maps ALE-Bench tasks and official judge results onto
AlphaApollo's `WorkflowInput` and `Verifier` contracts. It does not vendor or
automatically download any upstream source, task archive, generated instance,
or judge image. Manually provisioned official inputs stay in ignored directories
inside this package.

## Repository-local official inputs

Use the [official ALE-Bench dataset](https://huggingface.co/datasets/SakanaAI/ALE-Bench)
as an explicit `data_dir`. The dataset is CC BY-ND 4.0, so the loader preserves
each English statement verbatim and reads the official `problem_ids.txt` and
`<task_id>.zip` files in place. The unchanged statement remains
`WorkflowInput.problem`; the official sample input/output, statement image
members, and tools README are carried separately as `public_assets` and rendered
by the packaged workflow. Inputs record a temporary public-asset location plus each
image's relative path, media type, size, and SHA-256. During resource setup, the
Verifier copies only those declared images into that directory before the Solver
starts. A tool-capable solver can inspect the public files without copying binary
data into its token context or gaining access to the source archive. Each
Verifier owns and removes only its directories on shutdown. A canonical
asset-bundle hash plus hashes of the catalog, statement, and task archive are
recorded in every input. Private seeds and judge data never enter
model-accessible files.

From the AlphaApollo repository root, clone the official evaluator into this
package's ignored `upstream/` directory. The adapter targets release `v1.6.1`,
commit `f7d927906dc1dcd860ee086e4560d576438b1354` (Apache-2.0):

```bash
git clone https://github.com/SakanaAI/ALE-Bench.git \
  examples/math/ale_bench/upstream
git -C examples/math/ale_bench/upstream checkout --detach \
  f7d927906dc1dcd860ee086e4560d576438b1354
python -m pip install -e examples/math/ale_bench/upstream
```

Download the official dataset directly into the ignored package-local
`data/` directory:

```bash
hf download SakanaAI/ALE-Bench --repo-type dataset \
  --local-dir examples/math/ale_bench/data
```

Real scoring also requires Docker and the judge images documented upstream.
The configured `upstream_root` is required to be a clean Git checkout at the
pinned commit above, and the imported `ale_bench.__file__` must resolve under
that checkout's `src/ale_bench/` directory. Both conditions are checked before
and after scoring. The configured `data_dir` must already contain the selected
full or lite catalog and every referenced task archive; this adapter never
fills missing files or creates a package-owned cache. Each verification creates
one official session in a disposable cache and removes it after either a result
or an error. Only `ale_bench.data` is redirected to that cache while a session
starts; the process-wide Python temporary-directory setting is never changed.
The archive is rehashed before and after every score so mutated seeds, tools,
or standings cannot be reported under stale provenance.

## Native evaluation

### Release integration smoke

Install Apollo, Core/CLI and Diana in a fresh environment using the
[installation guide](../../../docs/INSTALL.md), then provision the official
inputs above. Install Pi 1.5.0 with Node >=22.19.0, and copy the Math-specific
provider example to a private Pi profile directory:

```bash
npm install --prefix /path/to/ale-pi --ignore-scripts \
  @earendil-works/pi-coding-agent@1.5.0
mkdir -m 700 /path/to/ale-pi-profile
cp examples/math/ale_bench/models.example.json /path/to/ale-pi-profile/models.json
export PI_CODING_AGENT_DIR=/path/to/ale-pi-profile
```

Edit `models.json` for your endpoint and model, and supply `ALE_API_KEY` through
your credential environment. Environment-backed keys use Pi's
`${ENVIRONMENT_VARIABLE}` syntax. The supplied profile declares text input; add
image input only if your served model supports it. MCP image delivery alone
does not establish that the model interprets images. Add your rootless Podman wrapper
to `PATH`, and set `DOCKER_HOST` for the official judge when using a custom socket.
The workspace tool image must already exist locally and contain Python and a
C++20 compiler; it is separate from the official judge image.

Copy `deployment.example.json` outside the source tree and fill in the paths,
local image digest, `/path/to/ale-pi/node_modules/.bin/pi` and Pi provider name.
The launcher records resolved YAML under
a new output directory. It does not install packages, download data, create
model servers or set a completion-token cap.

Run one task directly in Apollo:

```bash
python examples/math/ale_bench/run.py --deployment /path/to/deployment.json \
  --route apollo --task ahc001 --rounds 1 --output /path/to/new-apollo-smoke
```

Prepare a solver-only subject, then start evaluation directly in Diana:

```bash
python examples/math/ale_bench/run.py --deployment /path/to/deployment.json \
  --route diana --task ahc001 --output /path/to/new-diana-smoke
alphadiana validate /path/to/new-diana-smoke/diana.yaml
alphadiana run /path/to/new-diana-smoke/diana.yaml
```

Repeat `--task` to select a subset. Both routes use one sample and one worker.
Apollo uses one official public case per feedback round; Diana owns its normal
public scoring. The Diana smoke uses one proposal without Apollo's feedback
loop. Neither command uses private scoring or reproduces the published result
table. Inspect task status and actual tool/judge records, not just the process
exit code. Keep caches and outputs in a disposable test directory and remove
that directory after validation. Existing datasets and model services are reused.

### Configured workflows

The Apollo + Pi file-submission recipe also needs a compiler-capable workspace
image. `config_apollo_pi.yaml` reads `runtimes.solver.options.workspace_tool_image`
from `ALE_WORKSPACE_TOOL_IMAGE`; export a local pinned image ID (`sha256:...`, with
Python and a C++20 compiler) before preparing the run. Without it the run stops at
startup instead of spending a solver call that cannot save `solution.cpp`.
The image runs with rootless Podman. This grants only the task workspace to the direct
MCP tools; public files and the generated `solution.cpp` then reach the same
workspace used for candidate capture. The default independent Python sandbox is
not a C++ development image and does not share the host candidate file. See the
[tool bridge configuration](../../../docs/guides/reasoning/external-agent-tool-bridge.md).

See the [shared evaluation guide](../README.md#native-evaluation-ale-bench-horizonmath-algotune). Prepare selected public
inputs, then run the generated configuration with the native Workflow CLI:

```bash
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/ale_bench/config.yaml \
  --task-ids 0 --output runs/ale_bench-prepared
python -m alphaapollo.workflows.main --config runs/ale_bench-prepared/run.yaml \
  --set execution.samples=3
```

The example recipe uses paths relative to this directory.
Reusable implementation: `alphadiana.data_preprocess.math` and
`alphaapollo/domains/math/verification/`. Official scores and diagnostics
are preserved in native result records and reports. The launcher delegates
execution and scoring to packaged APIs; this directory contains no benchmark
implementation.

For public-feedback iteration, prepare `config_iterative.yaml` with `--rounds N`.
The next round's `{feedback}` includes the accepted-case count, zero-based public
case indices, statuses, scores, execution times, and available judge/compiler
diagnostics. Identical diagnostics appear once. Each diagnostic is limited to
4,000 characters and the public-case feedback addition to 12,000 characters;
both limits carry explicit truncation markers. Private evaluation keeps the
aggregate feedback only. The adapter does not serialize raw inputs, outputs,
reference answers, or the complete `details` record into the revision prompt.

## File submissions

Both recipes set `runtimes.solver.options.candidate_file: solution.cpp`.
The external agent writes and tests that file; its final reply can be a short
status and is not the submitted program. After each call, before workspace
cleanup or another revision, the runtime freezes the UTF-8 file contents in
`AgentResult.final_text` and records `metadata.candidate_artifact` with the filename
and SHA-256. Original replies remain in the agent turns. The ALE verifier checks
the snapshot digest and evaluates the exact bytes, without Markdown extraction.
Final selection uses the saved candidate and its digest, never the latest mutable
workspace file. Missing, empty, non-UTF-8, or symlink submissions fail explicitly;
there is no fallback to reply text. Existing callers without `candidate_file`
keep the text-submission contract. File submission requires `environment: none`.
