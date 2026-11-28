@echo off
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

set BUILD_DIR=build-sdk-win
set SDK_DIR=sdk

echo ========================================================
echo Building edgeMatching SDK (Static and Dynamic Libraries)
echo ========================================================

cmake -G "MinGW Makefiles" -S . -B "%BUILD_DIR%" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DTM_BUILD_GUI=OFF ^
    -DTM_BUILD_CLI=OFF ^
    -DTM_BUNDLE_RUNTIME=OFF

cmake --build "%BUILD_DIR%" --target tm_sdk tm_sdk_static --config Release -j 4

echo.
echo Installing SDK to %SDK_DIR%...
cmake --install "%BUILD_DIR%" --prefix "%SDK_DIR%"

echo.
echo ========================================================
echo edgeMatching SDK Build Completed Successfully!
echo ========================================================
