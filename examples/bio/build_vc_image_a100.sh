#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc.a100"
podman_bin="${PODMAN5_BIN:-podman}"
image_tag="${BIO_VC_IMAGE_TAG:-localhost/alphaapollo-bio-vc:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:?set BUILD_TMP_ROOT or TMPDIR outside the root filesystem}}"
cgroup_manager="${PODMAN_CGROUP_MANAGER:-cgroupfs}"

if ! "${podman_bin}" image inspect localhost/alphaapollo-state-apollo:v2 >/dev/null 2>&1; then
  echo "missing base image: localhost/alphaapollo-state-apollo:v2" >&2
  exit 2
fi

mkdir -p "${build_tmp_root}"
context="$(mktemp -d "${build_tmp_root%/}/alphaapollo-bio-vc-a100.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool"

cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${context}/bio_tool/"

"${podman_bin}" build \
  --cgroup-manager="${cgroup_manager}" \
  --pull=false \
  --network=none \
  --file "${containerfile}" \
  --tag "${image_tag}" \
  "${context}"

image_digest="$("${podman_bin}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
printf 'image=%s\nreference=%s@%s\n' "${image_tag}" "${image_tag%:*}" "${image_digest}"
