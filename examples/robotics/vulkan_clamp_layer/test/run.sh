#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# test/run.sh: build the layer and its in-process regression test (fake next layer) and run it.
# Set VULKAN_INCLUDE=<Vulkan-Headers>/include when the headers are not installed system-wide.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cc_inc=()
if [ -n "${VULKAN_INCLUDE:-}" ]; then
  cc_inc=(-I "$VULKAN_INCLUDE")
fi
${CC:-gcc} -O2 -Wall -Wextra -Werror -shared -fPIC "${cc_inc[@]}" -o "$out/layer.so" \
  "$here/../clamp_max_allocation_layer.c" -lpthread
${CC:-gcc} -O1 -Wall -Wextra -Werror -rdynamic "${cc_inc[@]}" -o "$out/layer_test" \
  "$here/layer_test.c" -ldl
# The same layer with calloc routed to the test's fault hook (test_calloc in layer_test.c).
${CC:-gcc} -O2 -Wall -Wextra -Werror -shared -fPIC -Dcalloc=test_calloc "${cc_inc[@]}" \
  -o "$out/layer_oom.so" "$here/../clamp_max_allocation_layer.c" -lpthread
"$out/layer_test" "$out/layer.so" "$out/layer_oom.so"
