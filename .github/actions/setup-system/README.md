# Immutable system dependencies in Apollo CI

All four existing CI jobs install the selected Core, Diana and Hebe sources
before resolving Apollo extras. The composite action uses full commit IDs and
installs the Core foundation, CLI and GUI as separate packages in one resolver
invocation. It does not fetch a floating branch or substitute same-named packages
from a public index. Ordinary public dependencies are still resolved normally.

The repository secret `ALPHA_SYSTEMS_READ_TOKEN` must provide read access to
`tmlr-group/AlphaCore`, `tmlr-group/AlphaDiana` and
`tmlr-group/AlphaHebe`. Contents read permission is sufficient for checkout;
no dependency-repository write permission is requested. The default token of one
private repository generally cannot read its private siblings. The action fails
explicitly when this configured input is absent and does not print the token or
persist Git credentials. Do not make repositories public or weaken protections
to satisfy this requirement.

Publish each pinned provider commit before publishing an Apollo candidate that
uses it. A token's existence and repository access, remote checkout and remote
CI completion must be verified on GitHub; local YAML checks or locally installed
source do not prove those conditions. No secret configuration is changed by this
action or the local refactor.

Dependency updates belong to the tested four-repository combination and require
the applicable review. The provider commits in `action.yml` identify code;
later documentation-only delivery commits need not replace them. Hebe's trusted
Diana source/wheel manifest must also match the selected Diana runtime. Keep
native framework pins and workload-specific extras in their existing jobs.

The wheel job retains Apollo target-composition resource checks and additionally
reads the canonical Core robotics and Hebe training resources. The main CPU,
OpenPI, robotics-boundary and training contract checks remain enabled. This
setup change does not claim native GPU, distributed or simulator acceptance.

For local package validation, `scripts/check_wheel.py` requires explicit approved
`--core-wheel` and `--cli-wheel` files; `--web` additionally requires
`--gui-wheel`. Verify them against the combination manifest first. The checker
records their hashes, builds Apollo, installs selected interaction providers and
tests the relocated commands. A separate environment installs only Core/Apollo
and verifies the API without CLI, GUI, model SDK, Diana or Hebe. Public entry-point
origin checks recognize the canonical Core generation owner. No provider wheel
is silently taken from a public index.
