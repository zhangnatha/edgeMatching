#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BUILD_DIR="build-sdk"
SDK_DIR="sdk"
CMAKE_BIN="${CMAKE_BIN:-cmake}"

echo "========================================================"
echo "Building edgeMatching SDK (Static & Dynamic Libraries)"
echo "========================================================"

"$CMAKE_BIN" -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTM_BUILD_GUI=OFF \
    -DTM_BUILD_CLI=OFF \
    -DTM_BUNDLE_RUNTIME=OFF

"$CMAKE_BIN" --build "$BUILD_DIR" --target tm_sdk tm_sdk_static --parallel

echo ""
echo "Installing SDK to $SDK_DIR..."
"$CMAKE_BIN" --install "$BUILD_DIR" --prefix "$SDK_DIR"

echo ""
echo "========================================================"
echo "edgeMatching SDK Build & Packaging Completed Successfully!"
echo "SDK Location: $SCRIPT_DIR/$SDK_DIR"
echo "========================================================"
