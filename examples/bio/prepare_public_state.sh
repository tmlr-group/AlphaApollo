#!/usr/bin/env bash
# Fetch the published K562 STATE assets and build the local, digest-bound runtime.
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: $0 WORK_DIRECTORY" >&2
  exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
reviewed="$root/alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
recipe="$root/docs/domains/bio/references/weighted-workflow.yaml"
release="$root/examples/bio/state-fewshot-k562-release.yaml"
host_python=$(command -v "${STATE_PYTHON:-python}")
mkdir -p -- "$1"
work=$(cd -- "$1" && pwd)
runtime="$work/arc-state"
download="$work/model"
binding="$work/state-model-binding.yaml"
for command in uv "${PODMAN_BIN:-podman}"; do
  if ! command -v "$command" >/dev/null; then
    echo "Required command is missing: $command" >&2
    exit 2
  fi
done
unset PYTHONPATH PYTHONHOME

runtime_profile=$("$host_python" - "$reviewed" "$recipe" "$release" "$download" <<'PY'
import hashlib
import sys
from pathlib import Path

import yaml
from alphacore.environments.bio.state_model import load_state_model_binding
from huggingface_hub import hf_hub_download

reviewed, recipe, release, download = map(Path, sys.argv[1:])
spec = load_state_model_binding(reviewed).model_spec
source = yaml.safe_load(recipe.read_text(encoding="utf-8"))["sources"]["state"]
if (source["checkpoint_sha256"], source["arc_state_version"]) != (
    spec.checkpoint_sha256,
    spec.arc_state_version,
):
    raise ValueError("Published STATE source does not match the reviewed model binding")

release_profile = yaml.safe_load(release.read_text(encoding="utf-8"))
runtime = release_profile["runtime"]
model_subdir = f"{spec.mode}/{spec.cell_context}"
files = {
    **release_profile["files"],
    "checkpoints/best.ckpt": spec.checkpoint_sha256,
    "config.yaml": spec.configuration_digest,
}
for name, expected_sha256 in files.items():
    path = hf_hub_download(
        repo_id=source["repository"],
        revision=source["revision"],
        filename=f"{model_subdir}/{name}",
        local_dir=download,
        token=False,
    )
    with open(path, "rb") as handle:
        actual_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"Published STATE file {name} does not match its reviewed SHA-256")
print("\t".join((
    spec.arc_state_version,
    runtime["python"],
    runtime["torch_backend"],
    runtime["torch_version"],
    model_subdir,
    f"localhost/alphaapollo-bio-vc-{spec.id.removeprefix('state-')}:source",
)))
PY
)
IFS=$'\t' read -r state_version python_version torch_backend torch_version model_subdir image_tag <<< "$runtime_profile"

if [[ ! -f "$runtime/pyvenv.cfg" ]]; then
  uv venv --python "$python_version" "$runtime"
fi
# arc-state 0.11.1 only requires transformers>=4.52.3. Transformers 5 validates
# LlamaConfig strictly and rejects the released checkpoint (hidden size 328,
# 12 heads), so keep the transformers 4.x series.
uv pip install --python "$runtime/bin/python" --torch-backend="$torch_backend" \
  "torch==$torch_version" "arc-state==$state_version" "transformers>=4.52.3,<5"
uv pip check --python "$runtime/bin/python"
uv pip freeze --python "$runtime/bin/python" > "$work/arc-state-versions.txt"

model_dir="$download/$model_subdir"
STATE_RUNTIME_DIR="$runtime" \
STATE_MODEL_DIR="$model_dir" \
STATE_BINDING="$reviewed" \
STATE_PYTHON="$host_python" \
BUILD_TMP_ROOT="${BUILD_TMP_ROOT:-$work}" \
BIO_VC_PULL_POLICY="${BIO_VC_PULL_POLICY:-missing}" \
BIO_VC_IMAGE_TAG="${BIO_VC_IMAGE_TAG:-$image_tag}" \
  bash "$root/examples/bio/build_vc_image.sh" | tee "$work/state-image-build.log"

reference=$(sed -n 's/^reference=//p' "$work/state-image-build.log")
"$host_python" - "$reviewed" "$reference" "$binding" <<'PY'
import sys
from pathlib import Path

import yaml
from alphacore.environments.bio.state_model import StateModelBinding, load_state_model_binding

source, reference, destination = sys.argv[1:]
document = load_state_model_binding(source).model_dump(mode="json")
document["runtime_binding"]["image_reference"] = reference
binding = StateModelBinding.model_validate(document)
path = Path(destination)
temporary = path.with_suffix(".yaml.tmp")
temporary.write_text(yaml.safe_dump(binding.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
temporary.replace(path)
PY
printf 'STATE model directory %s\nSTATE model binding %s\n' "$model_dir" "$binding"
