# Minimum Compatible Schema

Group 0 has ported the minimum Phase 03-05-compatible persistent records needed
by Problem, Reasoning/Verifier, Tool, Trajectory/Artifact, and Solution
boundaries. Compatibility is protected by round-trip tests and seven generated
JSON Schema snapshots.

Runtime convenience dataclasses, DataProto/tensors, backend handles, prompts,
and product policy stay with their owners. Adding or changing a persistent field
requires affected-consumer review and regenerated snapshots:

```bash
python -m alphaapollo.schema.export --write
python -m alphaapollo.schema.export
```
