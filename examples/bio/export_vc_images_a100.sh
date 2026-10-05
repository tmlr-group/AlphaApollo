#!/usr/bin/env bash
set -euo pipefail

# Export the eight digest-pinned Bio VC images built by
# examples/bio/build_vc_image_a100.sh so they can be loaded on another host
# (podman load preserves the immutable @sha256:<digest> reference).
#
#   bash examples/bio/export_vc_images_a100.sh
#
# Outputs one <release>.tar per checkpoint under ${STATE_IMAGE_EXPORT_DIR}
# (default ./state-image-export) and a MANIFEST.tsv with
# release / tag / image digest / tar sha256.

podman_bin="${PODMAN5_BIN:-podman}"
tag_suffix="${BIO_VC_IMAGE_TAG_SUFFIX:-v2}"
out_dir="${STATE_IMAGE_EXPORT_DIR:-./state-image-export}"
mkdir -p "${out_dir}"
manifest="${out_dir}/MANIFEST.tsv"
printf 'release\ttag\timage_digest\ttar_sha256\n' > "${manifest}"

for rel in fewshot/k562 fewshot/rpe1 fewshot/hepg2 fewshot/jurkat zeroshot/k562 zeroshot/rpe1 zeroshot/hepg2 zeroshot/jurkat; do
  tag="localhost/alphaapollo-bio-vc-${rel//\//-}:${tag_suffix}"
  tar_path="${out_dir}/${rel//\//-}.tar"
  echo "=== exporting ${rel} -> ${tar_path} ==="
  digest="$("${podman_bin}" image inspect "${tag}" --format '{{.Digest}}')"
  "${podman_bin}" save -o "${tar_path}" "${tag}"
  tar_sha="$(sha256sum "${tar_path}" | awk '{print $1}')"
  printf '%s\t%s\t%s\t%s\n' "${rel}" "${tag}" "${digest}" "${tar_sha}" >> "${manifest}"
done

echo
echo "=== MANIFEST.tsv ==="
cat "${manifest}"
echo
echo "Load on another host with:"
echo "  podman load -i <release>.tar   # preserves the @sha256 reference"
