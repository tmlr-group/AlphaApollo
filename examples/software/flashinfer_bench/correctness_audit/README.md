# Repeated-invocation correctness diagnostics

These probes supplement an archived official evaluation. They do not replace it,
prove universal correctness, or provide valid candidate timings. Run them only
in the isolated evaluation sandbox, never in a model-generation workspace.
Reference code is privileged evaluation data.

`package_probe.py CANDIDATE PAYLOAD_JSON NEW_OUTPUT` preserves the original bytes
as an exact prefix and appends `observer.py.txt`. The payload must contain:

- `task`, `method`, `seed`, `round` and `original_sha256`;
- the archived official `definition`, its reference's `reference_sha256` and the
  archived `resolved_eval_config` (including numerical tolerances);
- `reference_reads_inputs_only: true`, after inspecting that reference.

The observer is specific to native 3 warmups / 100 iterations / 5 trials. It
checks calls 5 and 104 for each tensor-identity trial slot, invokes the original
candidate once per native call, and compares against the official reference
computed before that invocation. Earlier natural input mutations remain; no
input resets or substituted candidate tensors are introduced. The reference
must not mutate inputs. Input aliasing or a different native invocation order
needs a separate audit, not automatic acceptance.

`collect.py MANIFEST NEW_REPORT` requires the same identity fields, an explicit
`numerical_protocol` (`atol`, `rtol`, `required_matched_ratio`), all expected
`workload_uuids`, and `logs` entries with `workload_uuid` and `path`. Each log must
be attributable to one isolated workload's native evaluation process. It checks
five trial slots × two calls per workload. Missing coverage is incomplete,
non-passed records fail, and conflicting duplicates are rejected. It exits
nonzero unless every expected record passed. Reports include log hashes and
`timing_valid: false`; never add probe timings to comparison curves.

CPU-only checks:

```sh
python -m unittest discover -s . -p 'test_*.py'
python verify_cpu_observer.py
```

The fake-tensor check exercises mutation preservation and a candidate that becomes
wrong only after repeated calls. It does not validate CUDA kernels or the
installed official API; verify those against the frozen sandbox before use.
