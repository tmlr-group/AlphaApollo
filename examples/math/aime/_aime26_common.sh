# Shared prelude for the three aime26 run scripts. Sourced, never executed.
#
# All three variants must read the same recipe: the same repository root, the
# same proxy handling for a local endpoint, and the same prepared build. One
# file is what keeps them from disagreeing about any of it.

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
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

# The dataset identity lives here, not in the preparer: this is what records
# which AIME build the three aime26 configs expect. `--output-root data` is
# relative to the repository root selected above, which is where the configs'
# `../../../../data/...` paths resolve to.
python -m alphacore_cli.evaluation.data_prepare_aime \
  --data-source MathArena/aime_2026 \
  --dataset-name aime2026_30 \
  --output-root data
