# Apollo final composition review

This is a preserved detailed review snapshot. Its original findings, candidate ranges and
then-pending statements remain intact. The [consolidated review](final-skill-review.md)
and [current V3 evidence](README.md) record subsequent corrections and validation.
Raw evidence names refer to the retained task archive, not files bundled beside this document.

Review target: `a7697092b32cbdef519597c76f1edda128c7b99e..f0b696cb47b77bed1bf1e69c3481989e0cbeeecd` in `AlphaApollo-v3-dev`.

The review used the exact Core skill `.agents/skills/3-review-pr/SKILL.md` and shared `review-checklist.md` from `5a7bf834463a7199ec4219a0bcae116c4c1101a6`, read with `git show`. Apollo `AGENTS.md`, `.agents/core-skills.json`, `DEVELOPMENT.md` and `docs/development/validation.md` were checked. The parent owns the issue/PR metadata, remote requirements and final integration decision. The user's task-specific human-review waiver does not waive server requirements.

## Findings

### [P1] Preserve the standalone STATE image verification operation

Changed location: `alphaapollo/common/execution/tools/bio/state_image_identity.py:151`.

Impact: Both supported STATE image builders execute this copied file during image construction and again after construction. The file now imports `alphacore_cli.state_image`, but the image contexts only contain the copied Bio operation files and the arc-state environment. They do not provision Core CLI or the full Apollo package. A valid, previously sufficient arc-state runtime therefore fails before the baked identity is verified. Installing only CLI would still be insufficient because that public command resolves the full Apollo provider module.

Evidence: `examples/bio/Containerfile.vc`, `Containerfile.vc.a100`, `build_vc_image.sh`, and `build_vc_image_a100.sh` retain the direct copied-file invocation. The base implementation parsed the same fixed flags locally. A cold copied-file probe with `python -I -S <copy> --help` succeeds at the base and fails with `ModuleNotFoundError: alphacore_cli` at the target; exact commands/output are in `state-image-repro/report.json` in the retained `.refactor/review` archive.

Repair: Parent-authorized isolated commit `b7d8ea3e78af719fa5e4b0e9a1f8779391c29b8d` on `refactor/626-review-state-image` changes the four private fixed invocations to call the existing `verify_state_image_identity` function using stdlib `runpy.run_path`. The public CLI stays in Core. All three absolute baked paths remain identical, including `/models/state-model`; no hash, axis, contract or runtime-version check is disabled. The commit is ready for parent integration and does not alter packaged runtime bytes.

### [P2] Include the command provider in the advertised SAM3 service profile

Changed location: `alphaapollo/common/execution/tools/robotics/serving/sam3.py:334`; dependency omission: `pyproject.toml:166`.

Impact: The documented `alphaapollo[robotics-services]` installation still supplies the `alphaapollo-sam3` entry point, but its implementation now unconditionally imports `alphacore_cli.sam3_server`. Neither the base dependency nor that service extra supplies CLI. A clean installation following `alphaapollo/common/execution/tools/robotics/serving/README.md` fails before the model or MCP server starts.

Evidence: Read the service extra, script entry point, README install command and the moved `main` implementation. With only CLI deliberately unavailable, the exact base `main()` handles `--help`; the target raises `ModuleNotFoundError`. `sam3-profile-repro/report.json` retains the exact probe. The initial probe incorrectly passed an argv argument to the base zero-argument function; that harness error is retained separately in `initial-harness-error.json` and is not used as evidence of a product failure.

Suggested repair: Include the independently installed CLI dependency in this command-oriented service extra, update the approved-provider installation example, and assert that the service profile declares its command provider. The parent owns this metadata repair to avoid concurrent `pyproject.toml` edits.

## Examined implementation and contract paths

- `alphaapollo/execution.py`: all input admission, public-only injected input, output/replay checks, actual Workflow dispatch, verifier candidate selection, trajectory deduplication and unknown-token summaries. Traced `WorkflowInput`, `WorkflowResult`, `StepResult`, `run_workflow`, the recorder and owned-resource context. Cancellation remains cooperative; no hard cancellation or protected-filesystem isolation claim was inferred.
- `alphaapollo/native_runtime.py`: every lazy export, API version and exact object identities; traced existing native task/result/backend contracts and cleanup tests. No new runner or training import was introduced in the facade.
- `alphaapollo/applications/optimization/adapters/workflow/{runtime,deadline,serialization,mutation}.py`: artifact identity, separate execution binding, parent checks, CAS codec metadata, idempotency keys, fresh repository loading, explicit selected-version adoption, mutation validation and deadline admission.
- `alphaapollo/applications/optimization/adapters/prompt.py`, `generation_sampling.py`, `main.py`, `config.py`: the explicit standalone optimizer resolver, scoring/trajectory pairing, request timeout propagation, partial response accounting, configured composition and extracted command operation.
- `scripts/check_improvement_loop.py`: complete script, frozen manifest components, development/holdout separation, repository and journal composition, rejection/partial evidence, promotion, disk reload, explicit subsequent execution and refusal to recreate a missing post-selection dispatch journal.
- `alphaapollo/workflows/{run,config,data,local,prepare_math,robotics,visualize}.py`, `_math/resources.py`, `_resources/environment.py`, `_robotics/{report,export}.py`: changed hunks and relevant complete functions/callers. Verified the optional formal imports are selected lazily, recipe-relative override binding remains unchanged, and local provenance subprocesses use remaining time plus a final control check.
- `alphaapollo/reasoning/runtime/{observability.py,external/smoke.py}`, `common/runtime_events.py`, and `reasoning/verification/math/{ale_bench,algotune,horizon_math,native,support}.py`: observation aliases, comparison cleanup, canonical dataset imports and external evaluator invocation.
- Corresponding Core CLI operations `workflow`, `robotics`, `robotics_report`, `math_preparation`, `optimization`, `external_smoke`, `trajectory_viewer` and `state_image`: traced legacy callers into the actual destination. All 20 moved viewer/export helper functions have identical normalized ASTs to their base implementation; only command dispatch changed. Both Robotics export functions are exact AST matches and retain evidence joins and copy restrictions.
- Extended deployment review: Bio image builders/Containerfiles and staged `state_worker`, `state_operation`, `state_parity_operation`, `container_entrypoint`, analysis/retrieval/chemistry operations; external MCP bridge interpreter/PYTHONPATH selection; circle-packing candidate harness; Math evaluator supervisor; SAM3 and RoboDojo service launchers. No additional introduced missing-provider defect was established in these paths. The analysis operation's existing Apollo registry import was already present at the base and was not reported as a new regression.

Read associated public execution, native runtime, external comparison, durable artifact, deadline, metering, prompt adapter, local improvement and fault-recovery tests. The migrated standalone optimizer tests were treated as provider/consumer context, not proof that deployment contexts were complete.

## Validation performed for this review

Commands used to obtain and trace the candidate included `git status --short`, `git rev-parse HEAD`, `git diff --stat`, `git diff --numstat`, scoped complete `git diff BASE..HEAD`, `git show BASE:path`, `rg`/`rg --files`, and bounded complete-function reads. The original review checkout was initially clean at the requested head; later parent-owned Learning repairs were observed and were not edited by this reviewer.

The exact targeted command, through the shared heavy check wrapper, was:

```text
.refactor/envs/apollo-313/bin/python -m pytest -q -ra
  tests/workflows/test_public_execution.py
  tests/reasoning/runtime/test_native_public_api.py
  tests/reasoning/runtime/test_external_smoke.py
  tests/applications/optimization/test_durable_workflow.py
  tests/applications/optimization/test_workflow_deadline.py
  tests/applications/optimization/test_standalone_metering.py
```

Result: **72 passed**, 2.05 seconds pytest / 4.72 seconds wrapper. Evidence: `.refactor/evidence/review/20261104T010257855912Z-apollo-composition-contracts-f0b696cb`. The wrapper records two unrelated Learning repair files dirty at startup and unchanged throughout; selected composition source remained the reviewed head. This is a source-candidate test, not an installed-wheel claim.

For the isolated STATE repair:

- `.refactor/envs/hebe-cpu/bin/python -m pytest -q -ra tests/installation/test_state_image_distribution.py tests/common/execution/tools/bio/test_state_image_identity.py`: **16 passed**, including actual CPU `torch.save`/`torch.load`, real pickle and package-metadata reads. All Alpha imports are blocked in the copied child context. Evidence: `review/20261104T010939173306Z-state-image-actual-torch-copied-context`.
- The same tests plus `tests/common/execution/tools/bio/test_state_operation.py` in `apollo-310`: **27 passed, 1 explicit missing-Torch skip**. Evidence: `review/20261104T010939180949Z-state-image-bio-profile-310`.
- Initial broader selection in `hebe-cpu`: **23 passed, 5 failed solely because that training environment lacks AnnData**. Retained evidence: `review/20261104T010836517695Z-state-image-copied-context-cpu`. Those five scientific operation cases passed when rerun in the provisioned Apollo Bio environment; no tests or dependencies were weakened.
- Ruff and format checks on the new distribution test, `bash -n` on both changed builders, and `git diff --check` passed. The four private commands were exercised as extracted from their actual source files with only fixed filesystem paths relocated into the test fixture.

No official STATE model assets, CUDA inference, complete Bio images, external paid agents or broad CPU suites were run for this bounded review. Existing final full-suite evidence was not treated as a substitute for the code-path review. The final integrated candidate and parent-owned SAM3 fix still require their respective follow-up checks.

## Summary

The original target has two concrete deployment/profile defects in this slice and is not a clean review result. The STATE defect is repaired and checked in an isolated commit; the SAM3 dependency correction is assigned to the parent. No additional actionable defect was established in the public execution, optimization, durable-loop, deadline or Workflow composition paths examined.
