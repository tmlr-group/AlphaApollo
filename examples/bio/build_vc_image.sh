#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_CHECKPOINT_SHA256="c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"
readonly STATE_VERSION="0.11.1"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc"
runtime_dir="${STATE_RUNTIME_DIR:?set STATE_RUNTIME_DIR to the arc-state uv tool directory}"
model_dir="${STATE_MODEL_DIR:?set STATE_MODEL_DIR to the Replogle K562 model directory}"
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

actual_checkpoint_sha256="$(sha256sum "${model_dir}/checkpoints/best.ckpt" | awk '{print $1}')"
if [[ "${actual_checkpoint_sha256}" != "${EXPECTED_CHECKPOINT_SHA256}" ]]; then
  echo "unexpected K562 checkpoint digest: ${actual_checkpoint_sha256}" >&2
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
  --build-arg "STATE_CHECKPOINT_SHA256=${EXPECTED_CHECKPOINT_SHA256}" \
  "${context}"

image_digest="$("${podman[@]}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
printf 'image=%s\nreference=%s@%s\n' "${image_tag}" "${image_tag%:*}" "${image_digest}"
