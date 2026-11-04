#!/usr/bin/env bash
set -euo pipefail
readonly ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
engine="podman"
storage=""
python_executable="${PYTHON:-python3}"
build_options=()

die() { echo "RoboCasa installer: $*" >&2; exit 2; }
value() { [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"; }
usage() {
  cat <<'EOF'
Build the RoboCasa365 simulator image from the pinned VLA evaluation harness.
Usage: bash requirements/robotics-robocasa/install.sh --root PATH [options]
  --root PATH       Required container storage and cache root
  --engine NAME     podman (default) or docker
  --python PATH     Bootstrap Python executable (default: python3)
  --base-image ID   Explicit harness base image
  --mirror PATH     Podman build-only Git mirrors under ROOT/builds/mirrors
  --assets PATH     Podman build-only RoboCasa asset cache
  --help            Show this help
Set ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST to an approved Core/CLI/Diana wheel manifest.
See docs/environments/robotics-harness.md for the schema and digest checks.
A successful build records image provenance; it does not certify scene execution.
Use containers.py exec to run the source verifier or a simulator command.
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      value "$1" "${2:-}"
      [[ "$2" == robocasa || "$2" == robocasa365 ]] || die "expected --env robocasa"
      shift 2 ;;
    --root)
      value "$1" "${2:-}"
      [[ -z "$storage" ]] || die "--root repeated"
      storage="$2"; shift 2 ;;
    --engine) value "$1" "${2:-}"; engine="$2"; shift 2 ;;
    --python) value "$1" "${2:-}"; python_executable="$2"; shift 2 ;;
    --base-image|--mirror|--assets)
      value "$1" "${2:-}"; build_options+=("$1" "$2"); shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option '$1'" ;;
  esac
done
[[ -n "$storage" ]] || die "--root is required"
case "$engine" in podman|docker) ;; *) die "unsupported engine '$engine'" ;; esac
command -v "$python_executable" >/dev/null || die "Python executable was not found"
exec "$python_executable" "$ROOT/alphaapollo/common/execution/robotics/containers.py" build \
  --env robocasa --engine "$engine" --root "$storage" "${build_options[@]}"
