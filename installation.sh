#!/usr/bin/env bash
# Historical installation entrypoint; implementation belongs to install/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/install/setup.sh" "$@"
