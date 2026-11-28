# Test taxonomy

| Directory | Covers |
| --- | --- |
| `unit/` | Local mechanisms and domain policy. Inner historical names keep existing test identities recognizable; imports target canonical owners. |
| `contracts/` | Public APIs, schemas, optional provider compatibility, and installation/resource boundaries |
| `integration/` | Workflows, task service, replay, and runnable examples |
| `fixtures/` | Shared immutable test inputs |

## Running tests

- Run tests using the selected documented dependency profile.
- Report optional native stacks, model credentials, and GPU/container profiles
  as selected, skipped, or deferred; fixture success is not real-provider
  acceptance.
- Installed-wheel qualification runs outside this checkout without editable
  sibling packages.

## Cross-repository optimization tests

Apollo keeps the consumer checks; engine and strategy regressions live in Hebe.

| Area | Apollo test | Hebe test |
| --- | --- | --- |
| Generation bridge | `integration/applications/optimization/test_generation_sampling.py` | — |
| Compute budget and metering | Consumer checks | `tests/unit/search/prompt/test_metering.py` |
| GEPA | `integration/applications/optimization/test_gepa_transport.py` (capability contract) | `tests/unit/text_opt_methods/gepa/test_engine.py` |
| ComBEE | `integration/applications/optimization/test_combee_generation_transport.py` (transport capabilities, concurrent map calls, persisted budget state) | `tests/unit/text_opt_methods/gepa/reflection/test_combee.py` |
