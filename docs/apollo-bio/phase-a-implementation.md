# Phase A implementation plan

Parent: [#507](https://github.com/tmlr-group/AlphaApollo/issues/507).
Owner: @ZYM66. Boundary reviewers: @XuanLi728 and @RuiqiuWang.

Xuan approved staged implementation on 2026-09-14. Runtime acceptance remains open.
The six required tools are response_matrix_inspect, feature_lookup, anndata_qc,
differential_expression, pathway_enrich, and bio_retrieve. A pass for one does not
qualify another. Phases B–F and #486 are outside this delivery.

## Work packages

| ID | Change | Code and tests | Done when | Depends on |
| --- | --- | --- | --- | --- |
| A1 | Reconcile retrieval PR #320 with main; reject unsupported empty captures | build_evidence_snapshot.py; preparation/retrieval tests; exports; example README; layout guard | No conflicts or restored legacy paths; nonempty snapshots replay; empty acquisition fails before publication; provider failure stays distinct | #320 |
| A2 | Resolve one opt-in tool bundle | NEW examples/bio/tool_bundle_config.py and configs/tool_bundle_smoke.yaml; NEW configuration tests | One resolver validates task/source/image bindings, producer closure and ordered effective grants; every consumer gets the same tuple and provenance digest | A1 integration |
| A3 | Run through the canonical Environment | NEW examples/bio/tool_bundle_smoke.py and tests/examples/bio/test_tool_bundle_smoke.py | Each task owns an Environment/grant map; MCP uses its task-local socket; no standalone-executor fallback; cross-task/post-termination calls fail before sandbox work | A2 |
| A4 | Compare scientific replay | tool_bundle_smoke.py and its tests | Declared scientific projection matches with different transport IDs; changed science/order/recipe/reference fails; original receipts/artifacts retained | A3 |
| A5 | Qualify each tool in a real image and model run | Existing builders, per-tool acceptance tests, retained captured artifacts | All six tools have native-reference, actual-image, model-call and replay evidence; enrichment consumes DE produced visibly in the same run | A3, A4, captured assets and execution resources |
| A6 | Publish Phase-A readiness | tool-catalog.md, examples/bio/README.md | Reviewers accept all six tools; failed/unrun gates remain visible; later phases remain ungrantable | A5 |

A1 stays on #320's main integration path. A2–A6 compose on feat/apollo-bio-v0 after
retrieval enters that branch through review. Do not merge the whole Bio integration
branch into #320. Preserve #474/#483 evaluation grants and #486's resolver.

## A1 contract

Retrieval revision: abc141f7cdd3b616fc1e15e2c08437976138296e.
Main used for reconciliation: 920f5b198acba5830c82364d3c7dc1bcdfc38555.

Preserve both PerturbHD and snapshot exports. Keep build_vc_image.sh and the separate
retrieval image. Replace the test's removed build_tool_image.sh reference with
build_vc_image.sh, retaining the assertion that VC does not package retrieval.

The v1 reader accepts nonempty JSONL only. build_snapshot raises EmptyCaptureUnsupported
when acquisition succeeds with zero records. The CLI exits nonzero and reports
empty_capture_unsupported before writing snapshot or provenance. Existing output files
remain unchanged. Keep provider/malformed-response errors separate. Do not invent a
sentinel or relax the reader. Missing candidate/kind pairs within a verified nonempty
snapshot still return no_match. Add no dependencies, source kinds, or default grants.

## A2–A4 contracts

- Bind captured response manifests, references, snapshot bytes and images in trusted config.
- Preserve tool schemas; no model-supplied path, backend, checkpoint or recipe.
- resolve_tool_bundle is the sole grant resolver for this composition.
- ExternalAgentRuntime gets an environment_factory returning a distinct Bio Environment
  and executor for each task. Reuse socket authentication and lifecycle.
- MCP forwards requests; it does not build a second Bio executor or own limits.
- Replay compares domain values, dispositions/order, source/query/task/index/recipe/image
  identities and resolved parent scientific content. Exclude only declared transport fields.
- A model trace proves execution and dynamic artifact handoff, not understanding.

## Per-tool acceptance

Every gate starts pending for the integrated release. Historical tests do not qualify a
changed image or worktree.

| Tool | Required input | Native-reference check | Image | Model path | Replay |
| --- | --- | --- | --- | --- | --- |
| response_matrix_inspect | Captured VC response manifest/matrix | H5AD dimensions/dtype/storage | Pending | Pending | Pending |
| feature_lookup | Captured response and feature IDs | Ordered resolution against captured axis | Pending | Pending | Pending |
| anndata_qc | Captured response and fixed profile | Native counts, coverage and numeric checks | Pending | Pending | Pending |
| differential_expression | Captured response and compatible basal/reference | Same layer, groups and measured universe | Pending | Pending | Pending |
| pathway_enrich | Visible DE and bound pathway/universe | Same native enrichment inputs | Pending | Pending | Pending |
| bio_retrieve | Captured nonempty PubMed snapshot | Selected records and complete pair dispositions | Pending | Pending | Pending |

Retain source/license decisions, input hashes, image/recipe identities, resource bounds,
receipts and error cases. Missing resources block the affected gate. A partial bundle
cannot be Ready.

## Checks

For A1:

```bash
python -m pytest -q tests/data_preprocess/bio/test_build_evidence_snapshot.py tests/common/execution/tools/bio/test_retrieval.py tests/examples/bio/test_layout.py
python -m pytest -q tests/common/execution/tools/bio tests/data_preprocess/bio tests/common/environment/test_default_environment.py tests/common/environment/test_gateway_tool_bridge.py
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo tests
git diff --check
```

Record outcomes when run. Mock-backed tests cannot satisfy image or paid model gates.

## A1 local implementation evidence

The reconciliation merge is `8ea8d32f`. It preserves #320 history and incorporates the
main revision named above. The empty-capture change and regression tests follow that
merge as a separate change.

| Check | Result |
| --- | --- |
| Preparation, retrieval and layout subset | 95 passed, 1 real-image test skipped |
| Bio tools, preparation, Environment and layout subset | 437 passed, 5 skipped |
| ruff check alphaapollo tests | Passed |
| ruff format --check alphaapollo tests | Passed, 617 files |
| python -m alphaapollo._schema_export | Passed |
| python -m compileall -q alphaapollo tests | Passed |
| git diff --check | Passed |
| python -m pytest -q | Collection stopped: three off-policy test modules import unavailable torch |

These checks used Python 3.12 in the reconciliation worktree. No dependency was
installed to satisfy unrelated training tests. The local Podman VM is stopped; no
new retrieval image or paid model episode was run. A1 code is ready for review;
integration into the PR/Bio branch and all A5 runtime gates remain pending.
