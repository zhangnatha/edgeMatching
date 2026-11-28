@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "ORIG_DIR=%~dp0"
if "%ORIG_DIR:~-1%"=="\" set "ORIG_DIR=%ORIG_DIR:~0,-1%"

echo ========================================================
echo [1/3] Checking build environment and path...
echo ========================================================

where cmake >nul 2>nul
if !errorlevel! neq 0 (
    if exist "D:\Program Files\CMake\bin\cmake.exe" (
        set "PATH=D:\Program Files\CMake\bin;!PATH!"
    ) else (
        echo [ERROR] cmake.exe not found in PATH.
        goto :failed
    )
)

where g++ >nul 2>nul
if !errorlevel! neq 0 (
    if exist "D:\SoftWare\x86_64-15.2.0-release-posix-seh-ucrt-rt_v13-rev0\mingw64\bin\g++.exe" (
        set "PATH=D:\SoftWare\x86_64-15.2.0-release-posix-seh-ucrt-rt_v13-rev0\mingw64\bin;!PATH!"
    )
)

set "BUILD_DIR=!ORIG_DIR!"

echo Working Directory: !BUILD_DIR!
cd /d "!BUILD_DIR!"

echo.
echo ========================================================
echo [2/3] Generating CMake build configuration...
echo ========================================================
cmake -G "MinGW Makefiles" -S . -B build-windows -DCMAKE_BUILD_TYPE=Release -DTM_BUILD_GUI=ON -DTM_BUILD_CLI=ON %*
if !errorlevel! neq 0 (
    echo [ERROR] CMake configuration failed!
    goto :failed
)

echo.
echo ========================================================
echo [3/3] Compiling targets (edgeMatching, tm_match, train, inference)...
echo ========================================================
cmake --build build-windows --target edgeMatching tm_match train inference gen_test refinement_regression -j 4
if !errorlevel! neq 0 (
    echo [ERROR] Build compilation failed!
    goto :failed
)

if exist "!BUILD_DIR!\3rdparty\windows\opencv\x64\mingw\bin" (
    copy /y "!BUILD_DIR!\3rdparty\windows\opencv\x64\mingw\bin\*.dll" "!BUILD_DIR!\build-windows\" >nul 2>nul
)
if exist "D:\SoftWare\x86_64-15.2.0-release-posix-seh-ucrt-rt_v13-rev0\mingw64\bin" (
    copy /y "D:\SoftWare\x86_64-15.2.0-release-posix-seh-ucrt-rt_v13-rev0\mingw64\bin\lib*.dll" "!BUILD_DIR!\build-windows\" >nul 2>nul
)

echo.
echo ========================================================
echo [SUCCESS] Compilation completed! Binaries are in build-windows.
echo ========================================================
goto :cleanup

:failed
echo.
echo ========================================================
echo [FAILED] Build failed. Please inspect the log above.
echo ========================================================

:cleanup
echo.
