#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc.a100"
podman_bin="${PODMAN5_BIN:-podman}"
base_image="${STATE_BASE_IMAGE:-localhost/alphaapollo-state-apollo:v3}"
state_release="${STATE_RELEASE:?set STATE_RELEASE e.g. fewshot/k562}"
checkpoint_sha="${STATE_CHECKPOINT_SHA256:?set STATE_CHECKPOINT_SHA256 to the baked checkpoint digest}"
image_tag="${BIO_VC_IMAGE_TAG:?set BIO_VC_IMAGE_TAG e.g. localhost/alphaapollo-bio-vc-fewshot-k562:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:?set BUILD_TMP_ROOT or TMPDIR outside the root filesystem}}"
cgroup_manager="${PODMAN_CGROUP_MANAGER:-cgroupfs}"

if [[ ! "${checkpoint_sha}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "STATE_CHECKPOINT_SHA256 must be 64 lowercase hex" >&2
  exit 2
fi
if ! "${podman_bin}" image inspect "${base_image}" >/dev/null 2>&1; then
  echo "missing base image: ${base_image}" >&2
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
  --build-arg "STATE_BASE_IMAGE=${base_image}" \
  --build-arg "STATE_RELEASE=${state_release}" \
  --build-arg "STATE_CHECKPOINT_SHA256=${checkpoint_sha}" \
  "${context}"

image_digest="$("${podman_bin}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
# Runtime re-verification: the built image must expose exactly one checkpoint
# at the canonical path with the declared digest.
actual_sha="$("${podman_bin}" run --rm --network=none --user 0 "${image_tag}" sh -c 'sha256sum /models/state-model/checkpoints/best.ckpt | awk "{print \$1}"')"
if [[ "${actual_sha}" != "${checkpoint_sha}" ]]; then
  echo "built image checkpoint mismatch: expected ${checkpoint_sha}, got ${actual_sha}" >&2
  exit 2
fi
printf 'release=%s\nimage=%s\nreference=%s@%s\n' "${state_release}" "${image_tag}" "${image_tag%:*}" "${image_digest}"
