#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_archive imgui 1.91.9b https://codeload.github.com/ocornut/imgui/tar.gz/refs/tags/v1.91.9b
project="$THIRDPARTY/src/imgui-cmake"; mkdir -p "$project"
cp "$REPO_ROOT/shell/imgui.CMakeLists.txt" "$project/CMakeLists.txt"
build="$THIRDPARTY/build/linux/imgui"; prefix="$THIRDPARTY/linux/imgui"
cmake -S "$project" -B "$build" -DIMGUI_SOURCE="$SOURCE" -DGLFW_PREFIX="$THIRDPARTY/linux/glfw" \
 -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel "$JOBS"
cmake --install "$build"
record_build 'Dear ImGui 1.91.9b' "$prefix"
cleanup_build "$build"
rm -rf "$project"
cleanup_source imgui 1.91.9b
