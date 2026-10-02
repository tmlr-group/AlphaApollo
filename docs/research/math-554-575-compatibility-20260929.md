# Math tool and MCP compatibility check: #554 + #575

Date: 2026-09-29

This is a bounded compatibility record for the review follow-up. It does not
claim that either open PR has been merged, and it does not replace the full
Math benchmark or evolving-method evaluation.

## Revisions checked

- PR #554 head: `12d42e4d705517f34db681ac444760a37d31f905`
- PR #575 head: `bcdedc20ad137ffc46394f1c95d9ae5dbc8ca8f9`
- Combined #554 + #575 baseline: `f811a342`
- Combined baseline plus the result-envelope fix: `7bc48659`
- The closed stacked integration reference #589 (`b9c23d35`) was also checked
  for the additional lifecycle and provider-usage corrections. It is evidence
  for validation, not a merge target.

## Review correction

`alphaapollo/workflows/data.py::_external_tool_event_payloads` now interprets
`tool_id`, `ok`, and structured `error` fields only when the external call is in
the AlphaApollo MCP namespace (`alphaapollo.*` or
`mcp__alphaapollo__*`). Native shell output and third-party MCP output remain
content, even when that content is JSON with the same keys. The provider's
normalized success/failure status remains authoritative for those calls.

This preserves strict envelope ID/error validation for AlphaApollo calls while
preventing a command such as `cat fixture.json` from turning ordinary JSON into
a false `ToolFailed` trajectory event.

## Information-flow consistency

The implementation and `docs/reasoning/math-information-flow.md` now agree on
these boundaries:

- raw/guided feedback changes only the supplementary guidance field; canonical
  stdout, stderr, exit status, artifacts, and Verifier results are unchanged;
- provider conversation state (`reuse_session`) and workspace state
  (`reuse_workspace`) are distinct from newly rendered Workflow/Verifier
  context;
- Environment-owned transitions are emitted through the canonical path, while
  direct external calls are matched by call ID into one durable `ToolCalled` or
  `ToolFailed` event;
- duplicate, orphaned, or missing call/result pairs remain evidence errors;
- MCP EOF/SIGTERM cleanup owns child-tool lifetime and does not create a later
  round or a synthetic Verifier observation.

Relevant code/tests are `external_agent_runtime.py`, `workflows/data.py`,
`test_external_result_envelopes.py`, `test_external_agent_runtime.py`,
`test_repeated_run.py`, and the MCP lifecycle tests.

## A100-1 validation

| Revision / scope | Result |
| --- | --- |
| PR #554 plus envelope fix, focused external/runtime suite | 363 passed, 3 skipped |
| Combined #554 + #575 plus envelope fix, compatibility suite | 386 passed, 68 skipped |
| Closed #589 combined reference, extended compatibility suite | 477 passed, 94 skipped |
| Real MCP raw/guided, Python sandbox, and SIGTERM checks | 4 passed; no `apollo_pod_*` containers remained |
| Full lint/format/schema/compile checks | Run separately on the final PR head; no schema change in this fix |

The live checks were CPU/API-only; no GPU was allocated. Provider live model
calls were not repeated. CGAL, MATLAB, and Sage remain dependency-gated as
already documented by #553.

## Intended landing order

1. Apply the envelope fix and information-flow documentation to #554.
2. Retarget/rebase #575 onto the reviewed #554 result.
3. Re-run the combined compatibility suite on the actual post-rebase merge
   result, including the lifecycle and usage checks from #589.
4. Merge only after the combined result is clean. The closed stacked PR #589 is
   not itself the merge target.
