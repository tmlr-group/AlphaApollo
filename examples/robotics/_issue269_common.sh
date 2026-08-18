# Shared prelude for the matched Issue 269 launchers. Sourced, never executed.

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

: "${ISSUE269_DATASET_ROOT:?set ISSUE269_DATASET_ROOT to issue269_libero_demo/v1}"
: "${ISSUE269_RUN_ROOT:?set ISSUE269_RUN_ROOT to a new immutable run directory}"
: "${ISSUE269_VLA_ENDPOINT:?set ISSUE269_VLA_ENDPOINT to the frozen Pi0.5 MCP endpoint}"

# Match the AIME launchers: inherited SOCKS/HTTP proxies must not capture a
# loopback model service, while explicitly remote endpoints keep their proxy.
case "$ISSUE269_VLA_ENDPOINT" in
  http://127.0.0.1:* | https://127.0.0.1:* | http://localhost:* | https://localhost:*)
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
    export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
    ;;
esac

# Experiments never preprocess implicitly. Refuse a missing, edited, or partial
# bundle before opening a simulator or contacting either model.
python -m examples.robotics.issue269.build_dataset \
  --output "$ISSUE269_DATASET_ROOT" \
  --verify-only >/dev/null
