# Workflow examples

`parallel_roles.py` builds a four-role workflow (`research`, `code`, `analysis`
run independently, then `synthesis` joins them) with scripted model responses.
It runs on CPU without a model endpoint and demonstrates orchestration only; it
does not measure model quality.

```bash
python examples/workflows/parallel_roles.py "$(mktemp -d)/parallel-roles"
```

The output argument must be a new directory. See
[execution and scheduling](../../docs/architecture/execution-and-scheduling.md)
for the `max_parallel_roles` setting it exercises.
