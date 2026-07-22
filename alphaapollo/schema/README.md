# Minimum Compatible Schema

Group 0 has ported the minimum Phase 03-05-compatible persistent records needed
by Problem, Reasoning/Verifier, Tool, Trajectory/Artifact, and Solution
boundaries. It also includes the safe inference-capture manifest reviewed by
Learning consumers. Compatibility is protected by round-trip tests and eight generated
JSON Schema snapshots.

Runtime DataProto/TensorDict objects, backend handles, prompt policy, and
product policy stay with their owners. Schema may describe tensor artifacts by
reference without importing torch or verl. Adding or changing a persistent field
requires affected-consumer review and regenerated snapshots:

```bash
python -m alphaapollo.schema.export --write
python -m alphaapollo.schema.export
```
