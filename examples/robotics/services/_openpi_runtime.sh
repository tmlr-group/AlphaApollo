#!/usr/bin/env bash

# The checkout setup command borrows the packaged service's preflight checks.
export ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ALPHAAPOLLO_OPENPI_SOURCE="${ALPHAAPOLLO_OPENPI_SOURCE:-${ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT}/third_party/openpi}"
source "${ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT}/alphaapollo/domains/robotics/policy/serving/openpi/_openpi_runtime.sh"
