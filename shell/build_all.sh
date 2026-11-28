#!/usr/bin/env bash
set -Eeuo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$script_dir/build_opencv_with_contrib.sh"
bash "$script_dir/build_glfw.sh"
bash "$script_dir/build_imgui.sh"

# Clean up empty build & src directories if all components are finished
rmdir "$script_dir/../3rdparty/build/linux" "$script_dir/../3rdparty/build" 2>/dev/null || true
rmdir "$script_dir/../3rdparty/src" 2>/dev/null || true
echo "==> All thirdparty libraries built and installed successfully."
