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

# The dataset identity lives here, not in the preparer: this script is what
# records which AIME build the configs below expect.
python -m alphaapollo.data_preprocess.prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data

python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_tool.yaml \
  "$@"
