#!/usr/bin/env bash

# Shared source and environment checks for the OpenPI server launchers.
# This file is sourced, never executed directly.

readonly OPENPI_EXPECTED_SHA="15a9616a00943ada6c20a0f158e3adb39df2ccac"
readonly OPENPI_REPO_ROOT="${ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT:-$PWD}"
case "${ALPHAAPOLLO_OPENPI_SOURCE:-${OPENPI_REPO_ROOT}/third_party/openpi}" in
  /*) readonly OPENPI_SOURCE_ROOT="${ALPHAAPOLLO_OPENPI_SOURCE:-${OPENPI_REPO_ROOT}/third_party/openpi}" ;;
  *) readonly OPENPI_SOURCE_ROOT="${OPENPI_REPO_ROOT}/${ALPHAAPOLLO_OPENPI_SOURCE}" ;;
esac

case "${ALPHAAPOLLO_OPENPI_VENV:-${OPENPI_SOURCE_ROOT}/.venv}" in
  /*)
    readonly OPENPI_VENV_ROOT="${ALPHAAPOLLO_OPENPI_VENV:-${OPENPI_SOURCE_ROOT}/.venv}"
    ;;
  *)
    readonly OPENPI_VENV_ROOT="${OPENPI_REPO_ROOT}/${ALPHAAPOLLO_OPENPI_VENV}"
    ;;
esac

openpi_die() {
  echo "OpenPI server: $*" >&2
  exit 2
}

openpi_source_matches_pin() {
  local revision
  revision="$(git -C "$OPENPI_SOURCE_ROOT" rev-parse HEAD 2>/dev/null)" || \
    return 1
  [[ "$revision" == "$OPENPI_EXPECTED_SHA" ]]
}

openpi_require_source() {
  local source_sha
  if ! source_sha="$(git -C "$OPENPI_SOURCE_ROOT" rev-parse HEAD 2>/dev/null)"; then
    openpi_die "cannot inspect the OpenPI checkout; set ALPHAAPOLLO_OPENPI_SOURCE to the pinned source directory"
  fi
  if [[ "$source_sha" != "$OPENPI_EXPECTED_SHA" ]]; then
    openpi_die "OpenPI checkout is ${source_sha}, expected ${OPENPI_EXPECTED_SHA}; initialize the pinned submodule or set ALPHAAPOLLO_OPENPI_SOURCE"
  fi

  local required_path
  for required_path in \
    pyproject.toml \
    uv.lock \
    src/openpi/__init__.py \
    src/openpi/policies/policy_config.py \
    src/openpi/serving/websocket_policy_server.py; do
    [[ -f "${OPENPI_SOURCE_ROOT}/${required_path}" ]] || \
      openpi_die "pinned OpenPI source is incomplete: missing ${required_path}"
  done

  local local_changes
  if ! local_changes="$(git -C "$OPENPI_SOURCE_ROOT" status --porcelain --untracked-files=normal)"; then
    openpi_die "cannot inspect the pinned OpenPI working tree"
  fi
  [[ -z "$local_changes" ]] || \
    openpi_die "third_party/openpi has local source changes; restore the pinned submodule before serving"
}

openpi_require_runtime() {
  openpi_require_source
  [[ -x "${OPENPI_VENV_ROOT}/bin/python" ]] || \
    openpi_die "runtime is not installed at ${OPENPI_VENV_ROOT}; run ./examples/robotics/services/setup_openpi_server.sh"
}
