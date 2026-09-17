#!/usr/bin/env bash
set -euo pipefail

arguments=("$@")
selected="simulator"
for ((index=0; index<${#arguments[@]}; index++)); do
  if [[ "${arguments[index]}" == --component ]]; then
    selected="${arguments[index+1]:-}"
  fi
done
if [[ "$selected" != policy ]]; then
  [[ "$selected" == simulator ]] || {
    echo "RoboMME installer: unsupported component '$selected'" >&2; exit 2;
  }
  forwarded=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --env)
        [[ "${2:-}" == robomme ]] || { echo "RoboMME installer: expected --env robomme" >&2; exit 2; }
        shift 2 ;;
      --component) shift 2 ;;
      *) forwarded+=("$1"); shift ;;
    esac
  done
  exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../robotics/install.sh" --env robomme "${forwarded[@]}"
fi

readonly ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
component="simulator"
source_path="${ROBOMME_SOURCE:-}"
venv_path=""
python_executable="python3.11"
skip_verify=false

die() { echo "RoboMME installer: $*" >&2; exit 2; }
value() { [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"; }
usage() {
  cat <<'EOF'
Install the pinned MME policy in a separate Python 3.11 environment.
Usage: bash requirements/robotics-robomme/install.sh --component policy [options]
  --component NAME  policy; simulator setup uses harness containers instead
  --venv PATH       New or owned environment (default: .venv-mme)
  --python PATH     Python 3.11 executable (default: python3.11)
  --source PATH     Clean official policy checkout at the pinned revision
  --skip-verify     Skip policy dependency verification
  --help            Show this help
Uses the official frozen uv.lock including runtime-required dev dependencies.
No model, simulator or training dataset is fetched.
For simulator containers: bash requirements/install.sh robotics --env robomme --root PATH
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) value "$1" "${2:-}"; [[ "$2" == robomme ]] || die "expected --env robomme"; shift 2 ;;
    --component) value "$1" "${2:-}"; component="$2"; shift 2 ;;
    --venv) value "$1" "${2:-}"; venv_path="$2"; shift 2 ;;
    --python) value "$1" "${2:-}"; python_executable="$2"; shift 2 ;;
    --source) value "$1" "${2:-}"; source_path="$2"; shift 2 ;;
    --skip-verify) skip_verify=true; shift ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option '$1'" ;;
  esac
done
case "$component" in
  policy)
    REVISION="ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
    source_path="${source_path:-${ROOT}/third_party/robomme_policy_learning}"
    venv_path="${venv_path:-${ROOT}/.venv-mme}"
    environment="mme"
    groups=()
    ;;
  *) die "unsupported component '$component'" ;;
esac
case "$venv_path" in /*) ;; *) venv_path="${ROOT}/${venv_path}" ;; esac
case "$source_path" in /*) ;; *) source_path="${ROOT}/${source_path}" ;; esac
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || die "Linux x86_64 is required"
command -v "$python_executable" >/dev/null || die "Python executable was not found"
[[ "$("$python_executable" --version 2>&1)" == Python\ 3.11.* ]] || die "Python 3.11 is required"
venv_path="$("$python_executable" -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$venv_path")"
source_path="$("$python_executable" -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$source_path")"
case "$venv_path" in
  / | "$ROOT" | "$ROOT/requirements" | "$ROOT/third_party" | "$ROOT/third_party/"* | "$source_path" | "$source_path/"*)
    die "refusing unsafe environment path '$venv_path'" ;;
esac
marker="$venv_path/.alphaapollo-robotics-environment.json"
if [[ -e "$venv_path" && ! -f "$marker" ]]; then
  die "$venv_path already exists without an ownership marker; refusing to overwrite it"
fi
if [[ -f "$marker" ]]; then
  "$python_executable" -I - "$marker" "$ROOT" "$source_path" "$environment" <<'PY'
import json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key, expected in {"schema_version": 1, "repository": sys.argv[2], "environment": sys.argv[4], "source": sys.argv[3]}.items():
    if record.get(key) != expected:
        raise SystemExit(f"RoboMME environment marker mismatch: {key}")
PY
fi
command -v uv >/dev/null || die "uv is required"
command -v git >/dev/null || die "git is required"
[[ -f "$source_path/uv.lock" && -f "$source_path/pyproject.toml" ]] || die "source checkout is incomplete"
[[ "$(git -C "$source_path" rev-parse HEAD)" == "$REVISION" ]] || die "source revision differs from $REVISION"
[[ -z "$(git -C "$source_path" status --porcelain --untracked-files=normal)" ]] || die "source checkout has local changes"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${venv_path}.cache}"
export TMPDIR="${TMPDIR:-${venv_path}.cache/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${UV_CACHE_DIR}/runtime}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${UV_CACHE_DIR}/matplotlib}"
export MS_ASSET_DIR="${MS_ASSET_DIR:-${UV_CACHE_DIR}/maniskill}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${XDG_CACHE_HOME}/cuda}"
export TORCH_HOME="${TORCH_HOME:-${XDG_CACHE_HOME}/torch}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${XDG_CACHE_HOME}/jax}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${XDG_CACHE_HOME}/pycache}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$MS_ASSET_DIR" \
  "$CUDA_CACHE_PATH" "$TORCH_HOME" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
if [[ ! -e "$venv_path" ]]; then
  uv venv --python "$python_executable" "$venv_path"
fi
[[ -x "$venv_path/bin/python" ]] || die "environment has no Python executable"
# Own the new directory before synchronization so failure retries cannot claim
# an unrelated environment. The marker is recreated after uv synchronization.
mark() {
  "$python_executable" -I - "$marker" "$ROOT" "$source_path" "$REVISION" "$environment" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "schema_version": 1, "repository": sys.argv[2], "environment": sys.argv[5],
    "source": sys.argv[3], "source_revision": sys.argv[4],
}, indent=2) + "\n")
PY
}
mark
UV_PROJECT_ENVIRONMENT="$venv_path" uv sync --project "$source_path" \
  --python "$python_executable" --frozen "${groups[@]}"
mark
uv pip check --python "$venv_path/bin/python"
if [[ "$skip_verify" == false ]]; then
  "$venv_path/bin/python" -I "$ROOT/requirements/robotics-robomme/verify.py" \
    --source "$source_path" --component "$component" --output "$venv_path/verification.json"
fi
echo "RoboMME dependencies installed at $venv_path"
