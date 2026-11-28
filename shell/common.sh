#!/usr/bin/env bash
set -Eeuo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
THIRDPARTY="$REPO_ROOT/3rdparty"
JOBS="${JOBS:-4}"
source_archive() {
    local name="$1" version="$2" url="$3"
    SOURCE="$THIRDPARTY/src/$name-$version"
    if [[ ! -d "$SOURCE" ]]; then
        mkdir -p "$THIRDPARTY/src"
        local archive="$THIRDPARTY/src/$name-$version.tar.gz"
        if [[ ! -f "$archive" ]]; then
            curl -fL --retry 3 --connect-timeout 30 "$url" -o "$archive.part"
            mv -- "$archive.part" "$archive"
        fi
        mkdir -p "$SOURCE"
        tar -xzf "$archive" --strip-components=1 -C "$SOURCE"
    fi
}
record_build() {
    printf 'Source build: %s\nCompiler: %s\n' "$1" "$(c++ --version | head -n1)" > "$2/source-build.txt"
}
cleanup_source() {
    local name="$1" version="$2"
    echo "==> [Cleanup] Removing source and archive for $name-$version..."
    rm -rf "$THIRDPARTY/src/$name-$version" \
           "$THIRDPARTY/src/$name-$version.tar.gz" \
           "$THIRDPARTY/src/$name-$version.tar.gz.part"
}
cleanup_build() {
    local build_dir="$1"
    echo "==> [Cleanup] Removing build directory: $build_dir..."
    rm -rf "$build_dir"
}
