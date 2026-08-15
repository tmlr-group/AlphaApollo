#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$repo_root"

# OpenAI/httpx constructs configured SOCKS transports before applying NO_PROXY.
# For a local endpoint, remove inherited proxies inside this subprocess. Keep
# them intact when ALPHAAPOLLO_BASE_URL explicitly selects a remote service.
case "${ALPHAAPOLLO_BASE_URL:-http://127.0.0.1:8001/v1}" in
  http://127.0.0.1:* | https://127.0.0.1:* | http://localhost:* | https://localhost:*)
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
    export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
    ;;
esac

python -m alphaapollo.data_preprocess \
  --out runs/prepared_data \
  build aime2026_30

python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/aime26_tool.yaml \
  "$@"
