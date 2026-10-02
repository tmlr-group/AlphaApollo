#!/usr/bin/env bash
set -euo pipefail

# This optional image runs existing fixed recipes on captured responses. It
# neither packages STATE nor grants inference; the VC image remains unchanged.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
podman_bin="${PODMAN_BIN:-podman}"
image_tag="${BIO_ANALYSIS_IMAGE_TAG:-localhost/alphaapollo-bio-analysis:v1}"
context="$(mktemp -d "${BUILD_TMP_ROOT:-${TMPDIR:-/tmp}}/apollo-bio-analysis.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool"
cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/response_matrix_inspection.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${context}/bio_tool/"
"${podman_bin}" build --network "${BIO_ANALYSIS_BUILD_NETWORK:-host}" \
  --file "${repo_root}/examples/bio/Containerfile.analysis" --tag "${image_tag}" "${context}"
"${podman_bin}" image inspect "${image_tag}" --format 'image={{index .RepoTags 0}} digest={{.Digest}}'
