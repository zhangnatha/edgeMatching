#!/usr/bin/env bash
set -e

BUILD_DIR="build-linux"
CMAKE_BIN="${CMAKE_BIN:-cmake}"

echo "========================================================"
echo "Building edgeMatching on Linux"
echo "========================================================"

"$CMAKE_BIN" -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTM_BUILD_GUI=ON \
    -DTM_BUILD_CLI=ON \
    -DTM_ENABLE_OPENMP=ON

"$CMAKE_BIN" --build "$BUILD_DIR" --parallel
