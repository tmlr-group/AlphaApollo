# Unified Math tool validation — 2026-09-09

This record covers the #488 unified-tool implementation on the A100 development
workspace. It is integration evidence, not a mathematical benchmark result or
a claim that every optional vendor runtime is installed.

## Identity

| Field | Value |
| --- | --- |
| Base revision | `6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae` |
| Branch | `feat/488-math-tool-unification` (A100 local; not pushed) |
| Python | 3.12.14 |
| Execution | CPU only; no model call and no GPU allocation |

## Offline regression

The pre-change regression selection, excluding Bio's unrelated optional pandas
collection dependency, was recorded before editing as:

```text
447 passed, 6 skipped
```

The final interface-specific command documented in `examples/math/TOOLS.md`
then produced:

```text
142 passed, 7 skipped
```

The changed Python files also passed Ruff check, Ruff format check, and
`git diff --check`.

This includes existing CGAL, MATLAB, SageMath, Regina, compatibility Python,
new public Python, Math catalog/descriptor, routed-bridge, real stdio discovery,
and Workflow composition tests. Skips are existing opt-in/live dependency
checks rather than converted passes.

The broader Common execution, Environment, Agent-runtime, and Workflow
regression passed:

```text
2018 passed, 31 skipped, 4 existing deprecation warnings
```

The Math example/demo collection produced `235 passed, 2 skipped, 1 failed`.
The sole failure is the existing CGAL factory test trying to start the absent
`alphaapollo-cgal-remesh:6.1.1` image; it occurs before any unified-tool path is
exercised and is retained as an environment prerequisite, not converted to a
pass.

All eight checked-in iterative Math configurations passed their no-model
composition check with `--validate-only --no-publish`: Steiner, robot routing,
non-obtuse mesh, job shop, CGAL remeshing, MATLAB topology, Sage spectral, and
knot simplification.

## Downstream compatibility preflight

The unmerged harness/evolving work in
[PR #495](https://github.com/tmlr-group/AlphaApollo/pull/495)
also changes `workflows/resources.py` and `tests/workflows/test_main.py`. Its head
`a81ba0cb19c05106b59ede1772b830f5a284e142` was merged with this branch only in
an isolated temporary worktree. Git reported no conflict, and the combined
external-runtime, tool-bridge, Workflow, and Math-memory selection passed:

```text
313 passed, 104 skipped
```

The temporary merge and branch were then removed; no #495 code is included in
this change. This is compatibility evidence, not approval or ownership of that
PR, and it should be repeated after either branch changes.

## Real MCP discovery and invocation

One real stdio MCP server advertised the following tools together:

```text
python_execute
cgal_surface_remesh
matlab_execute
sage_execute
regina_inspect
```

Observed calls:

| Tool | Result | Interpretation |
| --- | --- | --- |
| `python_execute` | Success; stdout `42`, exit 0 | Real rootless-Podman execution through the shared gateway |
| `cgal_surface_remesh` | Failed; missing workspace input, exit 2 | Attempted execution failure remained distinct from schema rejection |
| `matlab_execute` | Failed; matching MATLAB Engine package not installed, exit 1 | Explicit unavailable runtime; no fake success |
| `sage_execute` | Failed; `sage` executable unavailable, exit 127 | Explicit unavailable runtime; no fake success |
| `regina_inspect` | Failed; optional `math-regina` extra unavailable, exit 1 | Structured installation-category error |

All five responses used the same canonical MCP structured-content envelope.
After the client closed there were zero retained MCP bridge processes and zero
retained AlphaApollo containers.

The opt-in real Python smoke is reproducible with:

```bash
ALPHAAPOLLO_LIVE_MATH_TOOLS=1 \
  pytest -q tests/reasoning/runtime/test_external_bridge.py \
  -k live_entrypoint_executes_public_python
```

## Checks not completed on this host

| Check | Reason | Required environment |
| --- | --- | --- |
| Successful CGAL remesh | Pinned CGAL image/fixture not built in this clean validation environment | Build `alphaapollo-cgal-remesh:6.1.1` and provision a task-local mesh |
| Successful MATLAB call | MATLAB Engine is not installed | Licensed MATLAB plus matching Engine for Python |
| Successful SageMath call | `sage` is not installed | Supported SageMath distribution or `ALPHAAPOLLO_SAGE_COMMAND` |
| Successful Regina call | Regina optional extra is not installed in this venv | `python -m pip install -e ".[math-regina]"` |
| Real multi-harness model runs | Owned by harness/evolving validation; would incur model cost | Consume `examples/math/TOOLS.md` after interface review |

The existing merged tool-specific PRs and unit suites retain their own success
fixtures. Missing live environments here are reported as limitations, not as
tool or mathematical failures.

## Reused positive runtime evidence

This consolidation does not rerun licensed or heavyweight engines merely to
rename their entry points. Their merged, tool-specific records remain the
authoritative positive evidence, while the clean A100 run above verifies the
new joint discovery/routing and unavailable-dependency paths:

| Tool | Existing positive evidence retained by this interface |
| --- | --- |
| CGAL | [PR #323](https://github.com/tmlr-group/AlphaApollo/pull/323): real CGAL 6.1.1 smoke and an eight-round model-driven Workflow |
| MATLAB | [PR #404](https://github.com/tmlr-group/AlphaApollo/pull/404): MATLAB R2026a Update 4, bounded-output smoke, and eight direct tool calls |
| SageMath | [PR #412](https://github.com/tmlr-group/AlphaApollo/pull/412): SageMath 10.7 and eight direct tool calls |
| Regina | [PR #408](https://github.com/tmlr-group/AlphaApollo/pull/408): Regina 7.4 adapter smoke; [PR #409](https://github.com/tmlr-group/AlphaApollo/pull/409): model-driven tool/Verifier trajectory |
| Python | This branch's real MCP/Podman smoke (`42`, exit 0) |

## Negative lifecycle evidence to carry forward

A prior registered-Codex HorizonMath run showed five full-CPU search processes
accumulating after individual tool turns had already returned errors/timeouts.
That was a Codex native-tool process-tree behavior, not an invocation through
this unified MCP router. It remains a required negative case for downstream
harness cleanup validation and must not be represented as fixed by this change.
