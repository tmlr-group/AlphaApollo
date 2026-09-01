#!/usr/bin/env bash
set -euo pipefail

readonly STATE_VERSION="${STATE_VERSION:-0.11.1}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc"
runtime_dir="${STATE_RUNTIME_DIR:?set STATE_RUNTIME_DIR to the arc-state uv tool directory}"
model_dir="${STATE_MODEL_DIR:?set STATE_MODEL_DIR to the Replogle model directory}"
state_release="${STATE_RELEASE:?set STATE_RELEASE e.g. fewshot/k562}"
checkpoint_sha="${STATE_CHECKPOINT_SHA256:?set STATE_CHECKPOINT_SHA256 to the baked checkpoint digest}"
podman_bin="${PODMAN_BIN:-podman}"
image_tag="${BIO_VC_IMAGE_TAG:-localhost/alphaapollo-bio-vc:v1}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:?set BUILD_TMP_ROOT or TMPDIR outside the root filesystem}}"
podman=("${podman_bin}")
if [[ -n "${PODMAN_ROOT:-}" ]]; then
  podman+=(--root "${PODMAN_ROOT}")
fi
if [[ -n "${PODMAN_RUNROOT:-}" ]]; then
  podman+=(--runroot "${PODMAN_RUNROOT}")
fi
if [[ -n "${PODMAN_RUNTIME:-}" ]]; then
  podman+=(--runtime "${PODMAN_RUNTIME}")
fi

for required in \
  "${runtime_dir}/bin/state" \
  "${model_dir}/checkpoints/best.ckpt" \
  "${model_dir}/config.yaml" \
  "${model_dir}/var_dims.pkl" \
  "${model_dir}/pert_onehot_map.pt" \
  "${model_dir}/batch_onehot_map.pkl" \
  "${model_dir}/cell_type_onehot_map.pkl" \
  "${model_dir}/data_module.torch"; do
  if [[ ! -f "${required}" ]]; then
    echo "missing Bio VC image input: ${required}" >&2
    exit 2
  fi
done

if [[ ! "${checkpoint_sha}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "STATE_CHECKPOINT_SHA256 must be 64 lowercase hex" >&2
  exit 2
fi
actual_checkpoint_sha256="$(sha256sum "${model_dir}/checkpoints/best.ckpt" | awk '{print $1}')"
if [[ "${actual_checkpoint_sha256}" != "${checkpoint_sha}" ]]; then
  echo "unexpected checkpoint digest: ${actual_checkpoint_sha256}" >&2
  exit 2
fi

mkdir -p "${build_tmp_root}"
context="$(mktemp -d "${build_tmp_root%/}/apollo-bio-vc-build.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/runtime" "${context}/model/checkpoints" "${context}/bio_tool"

cp -a "${runtime_dir}/." "${context}/runtime/"
cp -a \
  "${model_dir}/config.yaml" \
  "${model_dir}/var_dims.pkl" \
  "${model_dir}/pert_onehot_map.pt" \
  "${model_dir}/batch_onehot_map.pkl" \
  "${model_dir}/cell_type_onehot_map.pkl" \
  "${model_dir}/data_module.torch" \
  "${context}/model/"
cp -a "${model_dir}/checkpoints/best.ckpt" "${context}/model/checkpoints/"
cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/analysis_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/response_matrix.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_operation.py" \
  "${context}/bio_tool/"

"${podman[@]}" build \
  --pull=false \
  --network=none \
  --file "${containerfile}" \
  --tag "${image_tag}" \
  --build-arg "STATE_VERSION=${STATE_VERSION}" \
  --build-arg "STATE_CHECKPOINT_SHA256=${checkpoint_sha}" \
  --build-arg "STATE_RELEASE=${state_release}" \
  "${context}"

image_digest="$("${podman[@]}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
# Runtime re-verification: the built image must expose exactly one checkpoint
# at the canonical path with the declared digest.
actual_sha="$("${podman[@]}" run --rm --network=none --user 0 "${image_tag}" sh -c 'sha256sum /models/state-model/checkpoints/best.ckpt | awk "{print \$1}"')"
if [[ "${actual_sha}" != "${checkpoint_sha}" ]]; then
  echo "built image checkpoint mismatch: expected ${checkpoint_sha}, got ${actual_sha}" >&2
  exit 2
fi
printf 'release=%s\nimage=%s\nreference=%s@%s\n' "${state_release}" "${image_tag}" "${image_tag%:*}" "${image_digest}"
