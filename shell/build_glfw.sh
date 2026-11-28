#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_archive glfw 3.4 https://codeload.github.com/glfw/glfw/tar.gz/refs/tags/3.4
build="$THIRDPARTY/build/linux/glfw"; prefix="$THIRDPARTY/linux/glfw"
cmake -S "$SOURCE" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
 -DBUILD_SHARED_LIBS=OFF -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF -DGLFW_BUILD_WAYLAND=OFF
cmake --build "$build" --parallel "$JOBS"
cmake --install "$build"
record_build 'GLFW 3.4' "$prefix"
if [[ -f "$SOURCE/LICENSE.md" ]]; then
    mkdir -p "$prefix/share/licenses/glfw"
    cp "$SOURCE/LICENSE.md" "$prefix/share/licenses/glfw/LICENSE.md"
fi
cleanup_build "$build"
cleanup_source glfw 3.4
