#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# install.sh [--uninstall]: build the maxMemoryAllocationSize clamp layer and register it as a
# per-user implicit Vulkan layer (or remove both again with --uninstall).
# Needs gcc and the Vulkan headers (vulkan/vulkan.h, vulkan/vk_layer.h); set VULKAN_INCLUDE=<dir>
# when they are not in the default include path (for example Vulkan-Headers v1.3.239/include).
# The layer stays inactive unless a process sets ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
prefix=$data/alphaapollo-vulkan-clamp-layer
manifest=$data/vulkan/implicit_layer.d/VkLayer_alphaapollo_clamp_max_allocation.json
library=$prefix/libVkLayer_alphaapollo_clamp_max_allocation.so
json_string_content() {
  local value=$1 character code index
  for ((index = 0; index < ${#value}; index++)); do
    character=${value:index:1}
    case "$character" in
      '"') printf '\\"' ;;
      '\') printf '\\\\' ;;
      *)
        printf -v code '%d' "'$character"
        if ((code < 32)); then
          printf '\\u%04x' "$code"
        else
          printf '%s' "$character"
        fi
        ;;
    esac
  done
}
if [ "${1:-}" = --uninstall ]; then
  rm -f "$manifest" "$library"
  rmdir "$prefix" 2>/dev/null || true
  echo "removed: $manifest $library"
  exit 0
fi
mkdir -p "$prefix" "$(dirname "$manifest")"
gcc -O2 -shared -fPIC ${VULKAN_INCLUDE:+-I "$VULKAN_INCLUDE"} -o "$library" \
  "$here/clamp_max_allocation_layer.c" -lpthread
manifest_template=$(<"$here/VkLayer_alphaapollo_clamp_max_allocation.json.in")
printf '%s%s%s\n' "${manifest_template%%@LIBRARY_PATH@*}" \
  "$(json_string_content "$library")" "${manifest_template#*@LIBRARY_PATH@}" > "$manifest"
echo "layer: $library"
echo "manifest: $manifest"
