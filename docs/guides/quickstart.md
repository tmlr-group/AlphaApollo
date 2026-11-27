# Run and inspect your first Apollo workflow

The source distribution includes this offline recipe, its input fixtures and
inspector, and the local-inference README. The linked live-model, Workbench and
benchmark guides require a full source checkout with repository access and their
separate assets; they are not bundled as offline source-distribution examples.

Use the [offline workflow CLI profile](../INSTALL.md#create-a-clean-quickstart-environment).
It needs only the checked-out example, Python dependencies and three reviewed
wheels. The recipe replaces the entire model backend with Apollo's built-in
scripted backend. The workflow, environment, result writer and inspector run
normally without model credentials, dataset download or a simulator.

## Run one deterministic task

Run from the Apollo checkout with the Quickstart environment active.

<!-- quickstart-check: apollo-run -->
```sh
alpha-workflow \
  --config examples/basic/local_inference/workflow.yaml \
  --set 'runtimes.solver.options.backend={type: fake, options: {text: "5"}}' \
  --workdir "$quick_root/apollo"

python -I examples/basic/local_inference/inspect_results.py "$quick_root/apollo" \
  --inputs examples/basic/local_inference/single.jsonl \
  > "$quick_root/inspection.json"
cat "$quick_root/inspection.json"
```

The workflow gets one public input. Its configured response is the string
`"5"`. The inspector should report `result_count: 1`, `trajectory_count: 1`,
`execution_issues: []`, `exact_text_matches: 1` and row status `completed`.
Under the row's response, check `backend_metadata.backend: fake`.
These observations verify the deterministic workflow and evidence.

| Output | What to inspect |
| --- | --- |
| `apollo/workflow_results.jsonl` | One completed result for `arithmetic-001` with final text `5` and a trajectory reference. |
| `apollo/trajectories.jsonl` | The linked runtime task and its generation request/response. |
| `apollo/workflow-step-000001.json` | Persisted output from the completed solver step. |
| `inspection.json` | Links the input, result and trajectory, and reports the fixture comparison. |

Both the approved wheel CLI and an editable Apollo checkout were exercised in
fresh macOS arm64 Python 3.13 environments with the reviewed Core and CLI wheels.

## Choose a live workload

| Goal | Extra inputs | Result to inspect |
| --- | --- | --- |
| Run one real local model request | Select `alphaapollo[api,cli]` and provision the model and endpoint in [small local inference](../../examples/basic/local_inference/README.md). | `workflow_results.jsonl` and `trajectories.jsonl`. The inspector checks completion and links the actual response to the input. |
| Run one scored AIME task | Select `alphaapollo[api,cli,data]`, provide benchmark access and use a local OpenAI-compatible endpoint supporting the recipe's `chat_template_kwargs`. Set `ALPHAAPOLLO_BASE_URL` and `ALPHAAPOLLO_MODEL`. | `report.json`, `report.md` and per-cell evidence. Check eligibility, grader result and failures separately. [AIME guide](../../alphaapollo/workflows/README.md#aime-2026-scored-runs) |
| Start browser tasks | Select `alphaapollo[web]` and set up a project/profile registry, state directory and model binding. | Open the printed loopback URL and check the task state and persisted evidence. [Workbench setup](environments/alpha-workbench.md) |

### Run one real request on a local model

Select the **Local model inference** profile and start the pinned
[llama.cpp server and Qwen 0.5B model](environments/mac-local-development.md#install-llamacpp-and-qwen25-05b-instruct-smoke-profile).
Wait for its health check and verify the served model ID. With the environment
active, run the same one-task workflow using its configured HTTP backend.
The port defaults to 8080. Set `APOLLO_LOCAL_PORT` if you chose a different port.

```sh
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
alpha-workflow \
  --config examples/basic/local_inference/workflow.yaml \
  --set "runtimes.solver.options.backend.options.base_url=http://127.0.0.1:${APOLLO_LOCAL_PORT:-8080}/v1" \
  --workdir "$quick_root/local-model"
python -I examples/basic/local_inference/inspect_results.py "$quick_root/local-model" \
  --inputs examples/basic/local_inference/single.jsonl \
  > "$quick_root/local-model-inspection.json"
```

Check one completed row, linked model-response evidence and
`execution_issues: []`. An exact-text match is reported separately.
The fresh macOS arm64 Python 3.13 run returned `5` from the pinned model
and recorded provider usage. Keep the server log with the trajectory if
diagnosing a failure. Stop the server using its recorded owner PID.

### Run one scored AIME task

For the scored AIME path, bound the first run to one task and give it its own
directory. The launcher prepares the AIME dataset before running the workflow.

```sh
bash examples/math/aime/run_aime26_vanilla.sh \
  --set execution.limit=1 --workdir "$quick_root/aime"
```

Use the linked AIME and browser guides for the measured scope of those workloads.

## Troubleshoot

| Symptom | Check |
| --- | --- |
| `alpha-workflow: command not found` or `No module named alphacore_cli` | Confirm the active Python environment, re-export the CLI closure, and install `alphaapollo[cli]` and the reviewed Core CLI wheel. |
| Invalid backend fields or a request tries to contact a model | Check that the `--set` value replaced the entire backend mapping. The fake backend accepts `text` as a string and has no endpoint fields. |
| Existing output refused, or a new attempt reads old evidence | Give each independent attempt a fresh `--workdir`. Use the documented resume path for an existing scored matrix. |
| Inspection reports missing or incomplete execution | Read `workflow-step-*.json` and the trajectory when present, then inspect the original command's exit and diagnostics. |
| Live provider rejects the request or returns no answer | Verify endpoint reachability, served model ID, key and the request options required by the selected recipe. For a scored run check dataset preparation separately. |

[Installation](../INSTALL.md) · [Workflow reference](../../alphaapollo/workflows/README.md) · [Documentation index](../README.md)
