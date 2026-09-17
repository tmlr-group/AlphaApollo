#!/usr/bin/env bash
set -euo pipefail
readonly ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
arguments=("$@")
environment=""
component="simulator"
engine="podman"
engine_selected=false
storage=""
python_executable="${PYTHON:-python3}"
policy_options=false

die() { echo "Robotics installer: $*" >&2; exit 2; }
value() { [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"; }
usage() {
  cat <<'EOF'
Build a simulator image using the pinned VLA evaluation harness.
Usage: bash requirements/install.sh robotics --env NAME --root PATH [options]
  --env NAME        libero, liberopro, calvin, robocasa, or robomme
  --root PATH       Required operator-owned container storage and cache root
  --engine NAME     podman (default) or docker
  --python PATH     Bootstrap Python executable (default: python3)
  --help            Show this help
RoboCasa means RoboCasa365; robocasa365 is accepted as a compatibility alias.
Simulator --venv, --source and --skip-verify options have been retired.
MME policy remains separate:
  bash requirements/robotics-robomme/install.sh --component policy --help
OpenPI model services also retain their separate runtime environments.
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) value "$1" "${2:-}"; [[ -z "$environment" ]] || die "--env repeated"; environment="$2"; shift 2 ;;
    --component) value "$1" "${2:-}"; component="$2"; shift 2 ;;
    --root) value "$1" "${2:-}"; [[ -z "$storage" ]] || die "--root repeated"; storage="$2"; shift 2 ;;
    --engine) value "$1" "${2:-}"; engine="$2"; engine_selected=true; shift 2 ;;
    --python) value "$1" "${2:-}"; python_executable="$2"; shift 2 ;;
    --venv|--source) value "$1" "${2:-}"; policy_options=true; shift 2 ;;
    --skip-verify) policy_options=true; shift ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option '$1'" ;;
  esac
done
[[ -n "$environment" ]] || die "--env is required"
case "$environment" in
  libero|liberopro|calvin|robocasa|robomme) ;;
  robocasa365) environment=robocasa ;;
  *) die "unsupported environment '$environment'" ;;
esac
if [[ "$component" == policy ]]; then
  [[ "$environment" == robomme ]] || die "policy component is available only for robomme"
  [[ -z "$storage" && "$engine_selected" == false ]] || die "policy uses --venv, not container --root/--engine"
  exec bash "$ROOT/requirements/robotics-robomme/install.sh" "${arguments[@]}"
fi
[[ "$component" == simulator ]] || die "unsupported component '$component'"
[[ "$policy_options" == false ]] || die "simulator venv options are retired; use --root for harness containers"
[[ -n "$storage" ]] || die "--root is required for simulator containers"
case "$engine" in podman|docker) ;; *) die "unsupported engine '$engine'" ;; esac
command -v "$python_executable" >/dev/null || die "Python executable was not found"
exec "$python_executable" "$ROOT/alphaapollo/common/execution/robotics/containers.py" build \
  --env "$environment" --engine "$engine" --root "$storage"
