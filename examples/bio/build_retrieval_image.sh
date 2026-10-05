#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
podman_bin="${PODMAN_BIN:-podman}"
image_tag="${BIO_RETRIEVAL_IMAGE_TAG:-localhost/alphaapollo-bio-retrieval:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:-/tmp}}"
build_network="${BIO_RETRIEVAL_BUILD_NETWORK:-host}"

context="$(mktemp -d "${build_tmp_root%/}/apollo-bio-retrieval-build.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool"
cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/retrieval.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/retrieval_operation.py" \
  "${context}/bio_tool/"

"${podman_bin}" build \
  --network "${build_network}" \
  --file "${repo_root}/examples/bio/Containerfile.retrieval" \
  --tag "${image_tag}" \
  "${context}"

"${podman_bin}" image inspect "${image_tag}" \
  --format 'image={{index .RepoTags 0}} id={{.Id}} digest={{.Digest}}'
