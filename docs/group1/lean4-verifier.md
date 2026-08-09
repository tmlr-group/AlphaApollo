# Configurable Lean4 verifier

`VanillaWorkflow` supports two verifier kinds through the same version-1 config:

- `llm_as_judge` (default): the existing model-backed, advisory verifier. It may
  drive revision or stop on `PASS`, but always remains non-certifying.
- `lean4`: deterministic Lean kernel checking in the no-network Lean sandbox. A
  successful check produces a candidate-bound witness and may set `certified=true`.

## Configuration

```yaml
verifier:
  kind: lean4
  lean4:
    image: alphaapollo-lean:v4.24.0
    command: [lake, env, lean]
    workdir: /workspace
    timeout_s: 300
    proof_placeholder: "{{proof}}"
    # Optional: omit to preserve solver.max_tokens. Set only when the backend
    # has enough context capacity for both the prompt and requested completion.
    # solver_max_tokens: 16384
```

The image, compiler command, working directory, timeout, placeholder, and formal
solver output budget are operator-owned configuration. Lean4 mode preserves
`solver.max_tokens` unless `verifier.lean4.solver_max_tokens` is explicitly set.
An explicit override must leave room for the input prompt within the backend's
context window. `llm_as_judge` also uses `solver.max_tokens` unchanged.
Candidate text is base64-encoded before it enters a fixed shell command; the
container runs without network or host mounts.

## Formal-dataset seam

The default source adapter expects `ProblemView.statement` to be a trusted Lean
theorem template containing exactly one configured placeholder, for example:

```lean
theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}
```

The model returns only the replacement proof term, either raw or in one `lean` /
`lean4` Markdown fence. The adapter binds that proof to the trusted theorem before
compilation. A dataset with a different representation can inject another
`Lean4SourceBuilder` without changing the verifier, witness, or workflow policy.

The verifier rejects `sorry`, `admit`, `axiom`, `opaque`, `unsafe`, direct
`sorryAx`, and attempts to disable warning-as-error. Compiler stdout/stderr, source
hashes, exit status, checker identity, and the complete candidate fingerprint are
stored in the deterministic witness. The Lean4 witness explicitly records
`producer=execution_sandbox/lean4_kernel`; its artifact producer and provenance are
the fixed deterministic Lean4 kernel checker, never the model.

The model and formal-math dataset experiment are intentionally not selected here;
their adapter/config can be added once the dataset contract is available.
