#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc"
runtime_dir="${STATE_RUNTIME_DIR:?set STATE_RUNTIME_DIR to the arc-state uv tool directory}"
model_dir="${STATE_MODEL_DIR:?set STATE_MODEL_DIR to the Replogle model directory}"
state_binding="${STATE_BINDING:?set STATE_BINDING to one reviewed state-*.yaml binding}"
state_python="${STATE_PYTHON:-python}"
podman_bin="${PODMAN_BIN:-podman}"
image_tag="${BIO_VC_IMAGE_TAG:-localhost/alphaapollo-bio-vc:v1}"
pull_policy="${BIO_VC_PULL_POLICY:-never}"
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

runtime_python_version="$("${runtime_dir}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "${runtime_python_version}" != "3.12" ]]; then
  echo "Bio VC image requires a Python 3.12 STATE runtime; got ${runtime_python_version}" >&2
  exit 2
fi

mkdir -p "${build_tmp_root}"
context="$(mktemp -d "${build_tmp_root%/}/apollo-bio-vc-build.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p \
  "${context}/runtime" \
  "${context}/model/checkpoints" \
  "${context}/bio_tool" \
  "${context}/identity" \
  "${context}/arc_state_patch"

prepare_args=(
  --binding "${state_binding}"
  --model-dir "${model_dir}"
  --model-python "${runtime_dir}/bin/python"
  --output-dir "${context}/identity"
)
if [[ -n "${STATE_PUBLIC_MAPPING_ROOT:-}" ]]; then
  prepare_args+=(--mapping-root "${STATE_PUBLIC_MAPPING_ROOT}")
fi
PYTHONPATH="${repo_root}" "${state_python}" \
  "${repo_root}/scripts/prepare_state_model_image.py" "${prepare_args[@]}" >/dev/null
identity="${context}/identity/state-model-identity.json"
state_release="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["release"])' "${identity}")"
checkpoint_sha="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_spec"]["checkpoint_sha256"])' "${identity}")"
state_version="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_spec"]["arc_state_version"])' "${identity}")"
model_spec_digest="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_spec_digest"])' "${identity}")"
tool_contract_version="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tool_contract_version"])' "${identity}")"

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
  "${repo_root}/alphaapollo/domains/bio/tools/_analysis" \
  "${repo_root}/alphaapollo/domains/bio/tools/analysis.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/analysis_operation.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/container_entrypoint.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/response_matrix.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/state_operation.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/state_worker.py" \
  "${repo_root}/alphaapollo/domains/bio/tools/state_image_identity.py" \
  "${context}/bio_tool/"
cp -a "${repo_root}/examples/bio/arc_state_patch/state" "${context}/arc_state_patch/"

"${podman[@]}" build \
  --pull="${pull_policy}" \
  --network=none \
  --file "${containerfile}" \
  --tag "${image_tag}" \
  --build-arg "STATE_VERSION=${state_version}" \
  --build-arg "STATE_CHECKPOINT_SHA256=${checkpoint_sha}" \
  --build-arg "STATE_RELEASE=${state_release}" \
  --build-arg "STATE_MODEL_SPEC_DIGEST=${model_spec_digest}" \
  --build-arg "STATE_TOOL_CONTRACT_VERSION=${tool_contract_version}" \
  "${context}"

image_digest="$("${podman[@]}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
# Use the same copied domain operation as the image build, without a host CLI dependency.
"${podman[@]}" run --rm --network=none --user 65532 "${image_tag}" \
  /opt/arc-state/bin/python -c 'import runpy; runpy.run_path("/opt/alphaapollo-bio/state_image_identity.py")["verify_state_image_identity"](identity_path="/opt/alphaapollo-bio/state-model-identity.json", mapping_path="/opt/alphaapollo-bio/state-public-mapping.json", model_dir="/models/state-model")' >/dev/null
printf 'release=%s\nimage=%s\nreference=%s@%s\n' "${state_release}" "${image_tag}" "${image_tag%:*}" "${image_digest}"
