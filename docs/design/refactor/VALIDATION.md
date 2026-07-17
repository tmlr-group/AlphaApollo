# Clean Foundation Validation

## Local evidence

```text
Python 3.13.13

python -m pytest -q
16 passed in 0.04s

python -m compileall -q alphaapollo tests/common
git diff --check
```

The foundation wheel also builds without downloading or installing Learning
dependencies:

```text
python -m pip wheel --no-deps --no-build-isolation . \
  --wheel-dir /tmp/alphaapollo-clean-wheel

alphaapollo-3.1.0.dev0-py3-none-any.whl
```

The wheel contains only `alphaapollo/__init__.py` and the implemented
`alphaapollo/common` Python modules. README-only migration anchors are not
packaged as accidental implementations.

## Claude pruning review

Claude Code reviewed the tracked file inventory and identified three blocking
cleanup requirements, all addressed in the working tree:

1. remove the root import of deleted `workflows.api`;
2. remove stale console entry points and heavyweight ML dependencies from
   `pyproject.toml`;
3. remove the verl submodule and `.gitmodules` together.

It also recommended README-only owner anchors rather than empty Python packages,
and removal of tests/docs tied to deleted implementations.

A second retained-surface review found three medium issues. The branch now:

1. keeps the Python 3.10-compatible non-generic `EnvStepOutput` rather than
   using a generic `TypedDict` that only works in newer Python versions;
2. preserves the NTU/verl-agent attribution for the Environment contract;
3. tests that API client construction receives `max_retries=3` and
   `timeout=300.0`.

Claude's final focused review reported no blocker or high finding and marked
the retained contract `READY`.

## Pending final evidence

- Python 3.10 clean-foundation tests and wheel build on A800 CPU;
- human Architecture and owner review.

No GPU validation is required for this foundation because it contains no GPU
runtime. A Learning owner will add GPU evidence when Learning is ported.
