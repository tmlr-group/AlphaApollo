#!/usr/bin/env bash
set -euo pipefail

readonly ROBOTICS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPOSITORY_ROOT="$(cd -- "${ROBOTICS_ROOT}/../.." && pwd)"
readonly DEFAULT_VENV="${REPOSITORY_ROOT}/.venv-robotics"
readonly ENVIRONMENT_MARKER=".alphaapollo-robotics-environment.json"

usage() {
  cat <<'EOF'
Install an AlphaApollo Robotics evaluator environment.

Usage:
  bash requirements/install.sh robotics --env libero [options]

Required:
  --env libero          Simulator/runtime compatibility target

Options:
  --venv <path>         Environment path (default: .venv-robotics)
  --python <executable> Python 3.11 executable (default: python3.11)
  --skip-verify         Install without dependency and simulator verification
  -h, --help            Show this help

The installer initializes the pinned LIBERO and OpenPI client sources. It does
not install the OpenPI JAX/CUDA server, download datasets, fetch simulator
assets, or download model checkpoints.
EOF
}

die() {
  echo "Robotics installer: $*" >&2
  exit 2
}

require_value() {
  local option="$1"
  local value="${2:-}"
  [[ -n "$value" && "$value" != -* ]] || die "${option} requires a value"
}

reject_unsafe_environment_path() {
  local candidate="$1"
  case "$candidate" in
    / | "$REPOSITORY_ROOT" | "$ROBOTICS_ROOT" | "${REPOSITORY_ROOT}/requirements")
      die "refusing unsafe environment path '${candidate}'"
      ;;
    "${REPOSITORY_ROOT}/third_party/libero" | "${REPOSITORY_ROOT}/third_party/libero/"* | \
      "${REPOSITORY_ROOT}/third_party/openpi" | "${REPOSITORY_ROOT}/third_party/openpi/"*)
      die "refusing environment path inside a pinned Robotics source checkout: '${candidate}'"
      ;;
  esac
}

environment=""
venv_path="$DEFAULT_VENV"
python_executable="python3.11"
skip_verify=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      require_value "$1" "${2:-}"
      environment="$2"
      shift 2
      ;;
    --venv)
      require_value "$1" "${2:-}"
      venv_path="$2"
      shift 2
      ;;
    --python)
      require_value "$1" "${2:-}"
      python_executable="$2"
      shift 2
      ;;
    --skip-verify)
      skip_verify=true
      shift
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

[[ -n "$environment" ]] || die "--env is required; currently implemented: libero"
[[ "$environment" == "libero" ]] || \
  die "unsupported Robotics environment '${environment}'; currently implemented: libero"

case "$venv_path" in
  /*) ;;
  *) venv_path="${REPOSITORY_ROOT}/${venv_path}" ;;
esac

reject_unsafe_environment_path "$venv_path"

marker_path="${venv_path}/${ENVIRONMENT_MARKER}"
if [[ -e "$venv_path" && ! -f "$marker_path" ]]; then
  die "${venv_path} already exists and is not an AlphaApollo Robotics environment; refusing to overwrite it"
fi

[[ "$(uname -s)" == "Linux" ]] || die "the Robotics environment currently supports Linux only"
[[ "$(uname -m)" == "x86_64" ]] || die "the Robotics environment currently supports x86_64 only"
command -v git >/dev/null 2>&1 || die "git is required"
command -v uv >/dev/null 2>&1 || \
  die "uv is required; install it from https://docs.astral.sh/uv/"
command -v "$python_executable" >/dev/null 2>&1 || \
  die "Python executable '${python_executable}' was not found"

python_version="$("$python_executable" --version 2>&1)"
[[ "$python_version" == Python\ 3.11.* ]] || \
  die "Python 3.11 is required, got '${python_version}'"

venv_path="$("$python_executable" -I - "$venv_path" <<'PY'
import pathlib
import sys

print(pathlib.Path(sys.argv[1]).resolve(strict=False))
PY
)"
reject_unsafe_environment_path "$venv_path"
marker_path="${venv_path}/${ENVIRONMENT_MARKER}"
if [[ -e "$venv_path" && ! -f "$marker_path" ]]; then
  die "${venv_path} already exists and is not an AlphaApollo Robotics environment; refusing to overwrite it"
fi

if [[ -f "$marker_path" ]]; then
  existing_python="${venv_path}/bin/python"
  [[ -x "$existing_python" ]] || \
    die "${venv_path} has an environment marker but no executable bin/python"
  "$existing_python" -I - "$marker_path" "$REPOSITORY_ROOT" "$environment" <<'PY'
import json
import pathlib
import sys

marker_path = pathlib.Path(sys.argv[1])
expected_repository = str(pathlib.Path(sys.argv[2]).resolve())
expected_environment = sys.argv[3]
try:
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    raise SystemExit(f"invalid Robotics environment marker {marker_path}: {exc}") from exc
expected = {
    "schema_version": 1,
    "repository": expected_repository,
    "environment": expected_environment,
}
for key, value in expected.items():
    if marker.get(key) != value:
        raise SystemExit(
            f"Robotics environment marker {key} mismatch: "
            f"expected {value!r}, got {marker.get(key)!r}"
        )
PY
fi

preflight_submodule() {
  local path="$1"
  local checkout="${REPOSITORY_ROOT}/${path}"
  if [[ -e "$checkout/.git" ]]; then
    local changes
    changes="$(git -C "$checkout" status --porcelain --untracked-files=normal)"
    [[ -z "$changes" ]] || \
      die "${path} has local changes; refusing to update the pinned source"
  fi
}

preflight_submodule third_party/libero
preflight_submodule third_party/liberopro
preflight_submodule third_party/openpi

echo "Initializing pinned Robotics sources"
GIT_LFS_SKIP_SMUDGE=1 git -C "$REPOSITORY_ROOT" submodule update --init --depth 1 \
  --checkout -- third_party/libero third_party/liberopro third_party/openpi

verify_submodule() {
  local path="$1"
  shift
  local expected_revision
  local actual_revision
  expected_revision="$(git -C "$REPOSITORY_ROOT" rev-parse "HEAD:${path}")"
  actual_revision="$(git -C "${REPOSITORY_ROOT}/${path}" rev-parse HEAD)"
  [[ "$actual_revision" == "$expected_revision" ]] || \
    die "${path} revision mismatch: expected ${expected_revision}, got ${actual_revision}"
  local sentinel
  for sentinel in "$@"; do
    [[ -f "${REPOSITORY_ROOT}/${path}/${sentinel}" ]] || \
      die "${path} is incomplete: missing ${sentinel}"
  done
  local changes
  changes="$(git -C "${REPOSITORY_ROOT}/${path}" status --porcelain --untracked-files=normal)"
  [[ -z "$changes" ]] || die "${path} has local changes; restore the pinned source before installing"
}

verify_submodule third_party/libero \
  setup.py \
  libero/libero/benchmark/__init__.py \
  libero/libero/envs/__init__.py
verify_submodule third_party/liberopro \
  setup.py \
  libero/libero/benchmark/__init__.py \
  libero/libero/envs/__init__.py
verify_submodule third_party/openpi \
  packages/openpi-client/pyproject.toml \
  packages/openpi-client/src/openpi_client/__init__.py

echo "Checking the Robotics manifest against its lockfile"
uv lock --project "$ROBOTICS_ROOT" --python "$python_executable" --check

if [[ ! -e "$venv_path" ]]; then
  echo "Creating the Robotics virtual environment at ${venv_path}"
  uv venv --python "$python_executable" "$venv_path"
fi

venv_python="${venv_path}/bin/python"
[[ -x "$venv_python" ]] || die "uv completed without creating ${venv_python}"

write_environment_metadata() {
  "$venv_python" -I - "$REPOSITORY_ROOT" "$venv_path" "$environment" "$marker_path" <<'PY'
import json
import pathlib
import sys

repository = pathlib.Path(sys.argv[1]).resolve()
venv = pathlib.Path(sys.argv[2]).resolve()
environment = sys.argv[3]
marker_path = pathlib.Path(sys.argv[4])
package_root = repository / "third_party" / "libero" / "libero" / "libero"
config_root = venv / "libero"
datasets_root = config_root / "datasets"
config_root.mkdir(parents=True, exist_ok=True)
datasets_root.mkdir(exist_ok=True)
config = {
    "benchmark_root": str(package_root),
    "bddl_files": str(package_root / "bddl_files"),
    "init_states": str(package_root / "init_files"),
    "datasets": str(datasets_root),
    "assets": str(package_root / "assets"),
}
(config_root / "config.yaml").write_text(
    json.dumps(config, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
marker = {
    "schema_version": 1,
    "repository": str(repository),
    "environment": environment,
}
marker_path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

# Claim the newly created environment before synchronization so a failed retry
# cannot overwrite an unrelated directory. uv may replace the whole venv when
# its interpreter changes, so this provisional metadata is rewritten below.
write_environment_metadata

echo "Synchronizing the locked Robotics environment at ${venv_path}"
UV_PROJECT_ENVIRONMENT="$venv_path" uv sync \
  --project "$ROBOTICS_ROOT" \
  --python "$python_executable" \
  --frozen \
  --no-dev

venv_python="${venv_path}/bin/python"
[[ -x "$venv_python" ]] || die "uv sync completed without creating ${venv_python}"

# uv sync can replace the virtual environment. Recreate the ownership marker
# and environment-local LIBERO config with the final interpreter before any
# verification is run or readiness is reported.
write_environment_metadata

"$venv_python" -I - "$REPOSITORY_ROOT" "$venv_path" <<'PY'
import pathlib
import os
import sys
import sysconfig
import tempfile

repository = pathlib.Path(sys.argv[1]).resolve()
venv = pathlib.Path(sys.argv[2]).resolve()
source = (repository / "third_party" / "libero").resolve()
purelib = pathlib.Path(sysconfig.get_path("purelib")).resolve()
try:
    purelib.relative_to(venv)
except ValueError as exc:
    raise SystemExit(f"virtual environment site-packages escaped {venv}: {purelib}") from exc
if not (source / "libero" / "libero" / "__init__.py").is_file():
    raise SystemExit(f"LIBERO source package is incomplete: {source}")
(purelib / "alphaapollo_libero_source.pth").write_text(
    f"{source}\n",
    encoding="utf-8",
)

# Robosuite 1.4.0 imports its global /tmp logger when macros_private.py is
# absent. Create the same private file as its setup_macros.py without importing
# robosuite first, so shared hosts cannot fail on another user's log file.
robosuite_root = purelib / "robosuite"
public_macros = robosuite_root / "macros.py"
private_macros = robosuite_root / "macros_private.py"
if robosuite_root.is_symlink() or not robosuite_root.is_dir():
    raise SystemExit(f"installed Robosuite package is not a regular directory: {robosuite_root}")
if public_macros.is_symlink() or not public_macros.is_file():
    raise SystemExit(f"installed Robosuite macros are not a regular file: {public_macros}")
try:
    macros = public_macros.read_bytes()
except OSError as exc:
    raise SystemExit(f"cannot read installed Robosuite macros {public_macros}: {exc}") from exc
temporary_path = None
try:
    with tempfile.NamedTemporaryFile(
        dir=robosuite_root,
        prefix=".macros_private.",
        delete=False,
    ) as temporary:
        temporary.write(macros)
        temporary_path = pathlib.Path(temporary.name)
    os.chmod(temporary_path, public_macros.stat().st_mode & 0o777)
    os.replace(temporary_path, private_macros)
except OSError as exc:
    raise SystemExit(f"cannot write private Robosuite macros {private_macros}: {exc}") from exc
finally:
    if temporary_path is not None:
        temporary_path.unlink(missing_ok=True)
PY

if [[ "$skip_verify" == false ]]; then
  echo "Checking locked dependencies"
  uv pip check --python "$venv_python"
  echo "Running Robotics runtime verification"
  LIBERO_CONFIG_PATH="${venv_path}/libero" \
  MUJOCO_GL="${MUJOCO_GL:-osmesa}" \
  PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL:-osmesa}}" \
  MPLBACKEND="${MPLBACKEND:-Agg}" \
    "$venv_python" -I "${ROBOTICS_ROOT}/verify.py"
fi

echo "Robotics environment is ready."
echo "Activate it with: source ${venv_path}/bin/activate"
echo "Set LIBERO_CONFIG_PATH=${venv_path}/libero before running LIBERO."
