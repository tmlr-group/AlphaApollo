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
if [ "${1:-}" = --uninstall ]; then
  rm -f "$manifest" "$library"
  rmdir "$prefix" 2>/dev/null || true
  echo "removed: $manifest $library"
  exit 0
fi
mkdir -p "$prefix" "$(dirname "$manifest")"
gcc -O2 -shared -fPIC ${VULKAN_INCLUDE:+-I "$VULKAN_INCLUDE"} -o "$library" \
  "$here/clamp_max_allocation_layer.c" -lpthread
sed "s#@LIBRARY_PATH@#$library#" "$here/VkLayer_alphaapollo_clamp_max_allocation.json.in" > "$manifest"
echo "layer: $library"
echo "manifest: $manifest"
