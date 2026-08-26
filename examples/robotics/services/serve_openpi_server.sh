#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=examples/robotics/services/_openpi_runtime.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_openpi_runtime.sh"

usage() {
  cat <<'EOF'
Usage: serve_openpi_server.sh --checkpoint PATH_OR_URI --checkpoint-identity PUBLIC_ID [--port PORT]

Start the pinned OpenPI pi05_libero WebSocket inference server in the
foreground. Startup fails unless JAX sees a GPU. The server binds 0.0.0.0,
provides GET /healthz on PORT, and reports source/config/device provenance in
the WebSocket handshake.

Options:
  --checkpoint PATH_OR_URI  Local checkpoint directory or remote URI (required)
  --checkpoint-identity ID  Public non-secret identifier or fingerprint (required)
  --port PORT               Listen port (default: 8000)
  -h, --help                Show this help

Environment:
  ALPHAAPOLLO_OPENPI_VENV   OpenPI virtualenv (default: third_party/openpi/.venv)
  OPENPI_DATA_HOME          Writable OpenPI checkpoint/tokenizer cache directory
EOF
}

checkpoint=""
checkpoint_identity=""
port="8000"

while (( $# > 0 )); do
  case "$1" in
    --checkpoint)
      (( $# >= 2 )) || openpi_die "--checkpoint requires a value"
      checkpoint="$2"
      shift 2
      ;;
    --checkpoint=*)
      checkpoint="${1#*=}"
      shift
      ;;
    --checkpoint-identity)
      (( $# >= 2 )) || openpi_die "--checkpoint-identity requires a value"
      checkpoint_identity="$2"
      shift 2
      ;;
    --checkpoint-identity=*)
      checkpoint_identity="${1#*=}"
      shift
      ;;
    --port)
      (( $# >= 2 )) || openpi_die "--port requires a value"
      port="$2"
      shift 2
      ;;
    --port=*)
      port="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      openpi_die "unknown argument: $1"
      ;;
  esac
done

[[ -n "$checkpoint" ]] || openpi_die "--checkpoint is required"
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || \
  (( 10#$port < 1 || 10#$port > 65535 )); then
  openpi_die "--port must be an integer from 1 to 65535"
fi

case "$checkpoint" in
  *://*)
    if [[ "$checkpoint" == *"?"* || "$checkpoint" == *"#"* ]] || \
      [[ "$checkpoint" =~ ^[A-Za-z][A-Za-z0-9+.-]*://[^/]*@ ]]; then
      openpi_die "remote checkpoint URI must use ambient credentials and omit userinfo, query, and fragment"
    fi
    ;;
  *)
    [[ -d "$checkpoint" ]] || openpi_die "local checkpoint directory does not exist"
    checkpoint="$(cd -- "$checkpoint" && pwd)"
    ;;
esac
[[ -n "$checkpoint_identity" ]] || openpi_die "--checkpoint-identity is required"
if [[ ! "$checkpoint_identity" =~ ^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$ ]]; then
  openpi_die "--checkpoint-identity must be a non-secret 1-256 character public identifier"
fi

openpi_require_runtime

echo "Starting OpenPI policy server"
echo "  source:              ${OPENPI_EXPECTED_SHA}"
echo "  config:              pi05_libero"
echo "  checkpoint identity: ${checkpoint_identity}"
echo "  port:                ${port}"
echo "  accelerator:         required JAX GPU"
echo "Warning: upstream OpenPI binds 0.0.0.0 without authentication or TLS; use a trusted network or firewall."

cd -- "$OPENPI_SOURCE_ROOT"
exec "${OPENPI_VENV_ROOT}/bin/python" -I \
  "${OPENPI_REPO_ROOT}/examples/robotics/services/openpi_policy_server.py" \
  --port "$port" \
  --checkpoint "$checkpoint" \
  --checkpoint-identity "$checkpoint_identity" \
  --openpi-source-revision "$OPENPI_EXPECTED_SHA"
