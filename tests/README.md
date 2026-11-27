# Test taxonomy

- `unit/` exercises local mechanisms and domain policy. Inner historical names keep
  the existing test identities recognizable; imports target canonical owners.
- `contracts/` covers public APIs, schemas, optional provider compatibility and
  installation/resource boundaries.
- `integration/` exercises workflows, task service, replay and runnable examples.
- `fixtures/` contains shared immutable test inputs.

Apollo's generation bridge regressions are in
`integration/applications/optimization/test_generation_sampling.py`. Hebe's
compute-budget and metering implementation regressions are in its
`tests/unit/search/prompt/test_metering.py`; Apollo retains the consumer checks.
GEPA engine regressions live in Hebe's `tests/unit/text_opt_methods/gepa/test_engine.py`;
Apollo's capability contract is in `integration/applications/optimization/test_gepa_transport.py`.
The ComBEE consumer tests in `integration/applications/optimization/test_combee_generation_transport.py`
cover Apollo transport capabilities, concurrent map calls and persisted budget state;
Hebe's strategy unit tests remain in `tests/unit/text_opt_methods/gepa/reflection/test_combee.py`.

Run tests using the selected documented dependency profile. Optional native stacks,
model credentials and GPU/container profiles must be reported as selected, skipped
or deferred; fixture success is not real-provider acceptance. Installed-wheel
qualification runs outside this checkout without editable sibling packages.
