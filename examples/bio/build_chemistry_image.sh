#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
podman_bin="${PODMAN_BIN:-podman}"
image_tag="${BIO_CHEMISTRY_IMAGE_TAG:-localhost/alphaapollo-bio-chemistry:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:-/tmp}}"
build_network="${BIO_CHEMISTRY_BUILD_NETWORK:-host}"

context="$(mktemp -d "${build_tmp_root%/}/apollo-bio-chemistry-build.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool"
cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/chemistry.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/chemistry_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${context}/bio_tool/"

"${podman_bin}" build \
  --network "${build_network}" \
  --file "${repo_root}/examples/bio/Containerfile.chemistry" \
  --tag "${image_tag}" \
  "${context}"

"${podman_bin}" image inspect "${image_tag}" \
  --format 'image={{index .RepoTags 0}} id={{.Id}} digest={{.Digest}}'
