#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_archive opencv 4.7.0 https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.7.0
opencv="$SOURCE"
source_archive opencv_contrib 4.7.0 https://codeload.github.com/opencv/opencv_contrib/tar.gz/refs/tags/4.7.0
build="$THIRDPARTY/build/linux/opencv"; prefix="$THIRDPARTY/linux/opencv"
cmake -S "$opencv" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
 -DOPENCV_EXTRA_MODULES_PATH="$SOURCE/modules" -DBUILD_LIST=core,imgproc,imgcodecs,calib3d,highgui,ximgproc \
 -DBUILD_ZLIB=ON -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DBUILD_OPENJPEG=ON -DBUILD_OPENEXR=ON \
 -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
 -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
 -DBUILD_opencv_gapi=OFF -DWITH_ADE=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_PROTOBUF=OFF \
 -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_FFMPEG=OFF -DWITH_OPENCL=OFF -DWITH_OPENMP=ON \
 -DWITH_TBB=OFF -DCPU_BASELINE=SSE2 -DCPU_DISPATCH= -DOPENCV_ENABLE_NONFREE=OFF
cmake --build "$build" --parallel "$JOBS"
cmake --install "$build"
if command -v patchelf >/dev/null 2>&1; then
    for f in "$prefix/lib"/*.so*; do
        if [[ -f "$f" && ! -L "$f" ]]; then
            patchelf --set-rpath '$ORIGIN' "$f" 2>/dev/null || true
        fi
    done
fi
record_build 'OpenCV+contrib 4.7.0' "$prefix"
cleanup_build "$build"
cleanup_source opencv 4.7.0
cleanup_source opencv_contrib 4.7.0
