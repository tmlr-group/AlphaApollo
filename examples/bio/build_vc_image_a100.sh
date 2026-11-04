#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${repo_root}/examples/bio/Containerfile.vc.a100"
podman_bin="${PODMAN5_BIN:-podman}"
base_image="${STATE_BASE_IMAGE:-localhost/alphaapollo-state-apollo:v3}"
model_dir="${STATE_MODEL_DIR:?set STATE_MODEL_DIR to the selected Replogle model directory}"
state_binding="${STATE_BINDING:?set STATE_BINDING to one reviewed state-*.yaml binding}"
mapping_root="${STATE_PUBLIC_MAPPING_ROOT:-${repo_root}/alphaapollo/configs/bio/state/public_mappings}"
state_python="${STATE_PYTHON:?set STATE_PYTHON to the interpreter with STATE dependencies}"
image_tag="${BIO_VC_IMAGE_TAG:?set BIO_VC_IMAGE_TAG e.g. localhost/alphaapollo-bio-vc-fewshot-k562:v2}"
build_tmp_root="${BUILD_TMP_ROOT:-${TMPDIR:?set BUILD_TMP_ROOT or TMPDIR outside the root filesystem}}"
cgroup_manager="${PODMAN_CGROUP_MANAGER:-cgroupfs}"

if ! "${podman_bin}" image inspect "${base_image}" >/dev/null 2>&1; then
  echo "missing base image: ${base_image}" >&2
  exit 2
fi

mkdir -p "${build_tmp_root}"
context="$(mktemp -d "${build_tmp_root%/}/alphaapollo-bio-vc-a100.XXXXXX")"
trap 'rm -rf "${context}"' EXIT
mkdir -p "${context}/bio_tool" "${context}/identity" "${context}/arc_state_patch"

PYTHONPATH="${repo_root}" "${state_python}" \
  "${repo_root}/scripts/prepare_state_model_image.py" \
  --binding "${state_binding}" \
  --mapping-root "${mapping_root}" \
  --model-dir "${model_dir}" \
  --output-dir "${context}/identity" >/dev/null
identity="${context}/identity/state-model-identity.json"
state_release="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["release"])' "${identity}")"
checkpoint_sha="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_spec"]["checkpoint_sha256"])' "${identity}")"
model_spec_digest="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_spec_digest"])' "${identity}")"
tool_contract_version="$("${state_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tool_contract_version"])' "${identity}")"

cp -a \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_worker.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_parity_operation.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/state_image_identity.py" \
  "${repo_root}/alphaapollo/common/execution/tools/bio/container_entrypoint.py" \
  "${context}/bio_tool/"

cp -a "${repo_root}/examples/bio/arc_state_patch/state" "${context}/arc_state_patch/"

"${podman_bin}" build \
  --cgroup-manager="${cgroup_manager}" \
  --pull=false \
  --network=none \
  --file "${containerfile}" \
  --tag "${image_tag}" \
  --build-arg "STATE_BASE_IMAGE=${base_image}" \
  --build-arg "STATE_RELEASE=${state_release}" \
  --build-arg "STATE_CHECKPOINT_SHA256=${checkpoint_sha}" \
  --build-arg "STATE_MODEL_SPEC_DIGEST=${model_spec_digest}" \
  --build-arg "STATE_TOOL_CONTRACT_VERSION=${tool_contract_version}" \
  "${context}"

image_digest="$("${podman_bin}" image inspect "${image_tag}" --format '{{.Digest}}')"
if [[ ! "${image_digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "cannot resolve immutable digest for ${image_tag}" >&2
  exit 2
fi
# Use the same copied domain operation as the image build, without a host CLI dependency.
"${podman_bin}" run --rm --network=none --user 65532 "${image_tag}" \
  /opt/arc-state/bin/python -c 'import runpy; runpy.run_path("/opt/alphaapollo-bio/state_image_identity.py")["verify_state_image_identity"](identity_path="/opt/alphaapollo-bio/state-model-identity.json", mapping_path="/opt/alphaapollo-bio/state-public-mapping.json", model_dir="/models/state-model")' >/dev/null
printf 'release=%s\nimage=%s\nreference=%s@%s\n' "${state_release}" "${image_tag}" "${image_tag%:*}" "${image_digest}"
