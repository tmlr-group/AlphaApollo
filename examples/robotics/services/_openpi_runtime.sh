#!/usr/bin/env bash

# The checkout setup command borrows the packaged service's preflight checks.
export ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ALPHAAPOLLO_OPENPI_SOURCE="${ALPHAAPOLLO_OPENPI_SOURCE:-${ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT}/third_party/openpi}"
source "${ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT}/alphaapollo/common/generation/vla/serving/openpi_libero/_openpi_runtime.sh"
