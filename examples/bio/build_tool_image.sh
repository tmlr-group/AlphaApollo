#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
podman_bin="${PODMAN_BIN:-podman}"
base_image="${BIO_TOOL_BASE_IMAGE:-localhost/alphaapollo-state:v1}"
image_tag="${BIO_TOOL_IMAGE_TAG:-localhost/alphaapollo-bio-tools:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:-/tmp}}"

base_id="$(${podman_bin} image inspect "${base_image}" --format '{{.Id}}')"
if [[ "${base_id}" =~ ^[0-9a-f]{64}$ ]]; then
  base_id="sha256:${base_id}"
fi
if [[ ! "${base_id}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable base image ID for ${base_image}" >&2
  exit 2
fi

context="$(mktemp -d "${build_tmp_root%/}/apollo-bio-tools-build.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool"
cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/response_matrix.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_operation.py" \
  "${context}/bio_tool/"

"${podman_bin}" build \
  --pull=false \
  --network=none \
  --file "${repo_root}/examples/bio/Containerfile.tools" \
  --build-arg "BASE_IMAGE=${base_id}" \
  --tag "${image_tag}" \
  "${context}"

"${podman_bin}" image inspect "${image_tag}" \
  --format 'image={{index .RepoTags 0}} id={{.Id}} digest={{.Digest}}'
