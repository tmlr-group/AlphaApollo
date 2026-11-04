#!/usr/bin/env bash
set -euo pipefail

readonly REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

environment=""
engine="podman"
storage=""
python_executable="${PYTHON:-python3}"
build_options=()

die() {
  echo "Robotics installer: $*" >&2
  exit 2
}

value() {
  [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
}

usage() {
  cat <<'EOF'
Build a robotics simulator image from the pinned VLA evaluation harness.

Usage:
  bash requirements/install.sh robotics --env ENV --root PATH [options]

Required:
  --env ENV        libero, liberopro or vlabench
  --root PATH      Persistent container storage, cache, data and output root

Options:
  --engine NAME    podman (default) or docker
  --python PATH    Bootstrap Python executable (default: python3)
  --base-image ID  Explicit harness base image
  --mirror PATH    Podman build-only Git mirrors under ROOT/builds/mirrors
  --assets PATH    Required verified LIBERO-Pro asset snapshot
  -h, --help       Show this help

Set ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST to an approved Core/CLI/Diana wheel manifest.
See docs/environments/robotics-harness.md for the schema and digest checks.
The host installs no LIBERO, LIBERO-Pro, MuJoCo, Robosuite or Torch runtime.
Simulator sources and dependencies stay inside the benchmark-specific image.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      value "$1" "${2:-}"
      [[ -z "$environment" ]] || die "--env repeated"
      environment="$2"
      shift 2
      ;;
    --root)
      value "$1" "${2:-}"
      [[ -z "$storage" ]] || die "--root repeated"
      storage="$2"
      shift 2
      ;;
    --engine)
      value "$1" "${2:-}"
      engine="$2"
      shift 2
      ;;
    --python)
      value "$1" "${2:-}"
      python_executable="$2"
      shift 2
      ;;
    --base-image | --mirror | --assets)
      value "$1" "${2:-}"
      build_options+=("$1" "$2")
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      die "unknown option '$1'"
      ;;
  esac
done

[[ -n "$environment" ]] || die "--env is required"
case "$environment" in
  libero | liberopro | vlabench) ;;
  *) die "unsupported Robotics environment '${environment}'; expected libero, liberopro or vlabench" ;;
esac
[[ -n "$storage" ]] || die "--root is required"
case "$engine" in
  podman | docker) ;;
  *) die "unsupported engine '$engine'" ;;
esac
command -v "$python_executable" >/dev/null || die "Python executable was not found"

exec "$python_executable" \
  "$REPOSITORY_ROOT/alphaapollo/common/execution/robotics/containers.py" build \
  --env "$environment" \
  --engine "$engine" \
  --root "$storage" \
  "${build_options[@]}"
