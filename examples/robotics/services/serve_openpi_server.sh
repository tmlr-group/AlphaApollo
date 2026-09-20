#!/usr/bin/env bash
set -euo pipefail

# Compatibility command for source checkouts; production resources are packaged.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT="$repo_root"
export ALPHAAPOLLO_OPENPI_SOURCE="${ALPHAAPOLLO_OPENPI_SOURCE:-${repo_root}/third_party/openpi}"
exec bash "${repo_root}/alphaapollo/common/generation/vla/serving/openpi_libero/serve_openpi_server.sh" "$@"
