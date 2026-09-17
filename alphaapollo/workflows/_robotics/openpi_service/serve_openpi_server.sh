#!/usr/bin/env bash
set -euo pipefail

# The sibling helper and Python server ship in the same installed package.
readonly OPENPI_SERVICE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$(dirname -- "${BASH_SOURCE[0]}")/_openpi_runtime.sh"

usage() {
  cat <<'EOF'
Usage: serve_openpi_server.sh --checkpoint PATH_OR_URI --checkpoint-identity PUBLIC_ID [--host HOST] [--port PORT]

Start the pinned OpenPI pi05_libero WebSocket inference server in the
foreground. Startup fails unless JAX sees a GPU. The server binds loopback by
default, provides GET /healthz on PORT, and reports source/config/device
provenance in the WebSocket handshake.

Options:
  --checkpoint PATH_OR_URI  Local checkpoint directory or remote URI (required)
  --checkpoint-identity ID  Operator-supplied public label; not content-verified (required)
  --host HOST               Bind host (default: 127.0.0.1)
  --port PORT               Listen port (default: 8000)
  -h, --help                Show this help

Environment:
  ALPHAAPOLLO_OPENPI_SOURCE Pinned OpenPI checkout (default: ./third_party/openpi)
  ALPHAAPOLLO_OPENPI_VENV   OpenPI virtualenv (default: third_party/openpi/.venv)
  OPENPI_DATA_HOME          Writable OpenPI checkpoint/tokenizer cache directory
EOF
}

checkpoint=""
checkpoint_identity=""
host="127.0.0.1"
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
    --host)
      (( $# >= 2 )) || openpi_die "--host requires a value"
      host="$2"
      shift 2
      ;;
    --host=*)
      host="${1#*=}"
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
if [[ -z "$host" || "$host" =~ [[:space:]] ]]; then
  openpi_die "--host must be a non-empty hostname or IP address without whitespace"
fi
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
export ALPHAAPOLLO_OPENPI_SOURCE="$OPENPI_SOURCE_ROOT"

echo "Starting OpenPI policy server"
echo "  source:              ${OPENPI_EXPECTED_SHA}"
echo "  config:              pi05_libero"
echo "  checkpoint label:    ${checkpoint_identity} (operator-supplied, unverified)"
echo "  host:                ${host}"
echo "  port:                ${port}"
echo "  accelerator:         required JAX GPU"
case "$host" in
  localhost|127.*|::1)
    ;;
  *)
    echo "Warning: OpenPI has no authentication or TLS; protect this non-loopback bind with a firewall or trusted private network."
    ;;
esac

cd -- "$OPENPI_SOURCE_ROOT"
exec "${OPENPI_VENV_ROOT}/bin/python" -I \
  "${OPENPI_SERVICE_ROOT}/openpi_policy_server.py" \
  --host "$host" \
  --port "$port" \
  --checkpoint "$checkpoint" \
  --checkpoint-identity "$checkpoint_identity"
