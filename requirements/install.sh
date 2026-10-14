#!/usr/bin/env bash
set -euo pipefail

readonly REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Install one AlphaApollo domain environment.

Usage:
  bash requirements/install.sh <domain> [domain options]

Implemented domains:
  robotics    Robotics simulator and evaluator environments

Examples:
  bash requirements/install.sh robotics --env libero --root /data/robotics-runtime
  bash requirements/install.sh robotics --help
EOF
}

die() {
  echo "AlphaApollo installer: $*" >&2
  exit 2
}

if [[ $# -eq 0 ]]; then
  usage >&2
  die "a domain is required"
fi

domain="$1"
shift

case "$domain" in
  -h | --help)
    usage
    ;;
  robotics)
    exec "${REPOSITORY_ROOT}/requirements/robotics/install.sh" "$@"
    ;;
  *)
    die "unsupported domain '${domain}'; currently implemented: robotics"
    ;;
esac
