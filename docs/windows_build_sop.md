# Windows 构建与打包 SOP

适用于 Windows 10/11，使用原生 PowerShell 和同一套 x64 MinGW-w64。
提前安装 Git、CMake 3.16+、MinGW-w64、Python 3.6+，确认 `tar.exe`、
`curl.exe` 可用。Perl 可使用 PATH 中的独立 Strawberry Perl，或 Git 自带 Perl（脚本会从 `git.exe` 位置自动查找并桥接，隔离 `sh.exe`）；若 Strawberry Perl 未加入 PATH，可设置 `STRAWBERRY_PERL` 指向其安装目录、`bin` 目录或 `perl.exe`。MinGW 的 `bin` 放在 PATH 前面，Git/MSYS 的 `usr/bin` 切勿加入全局 PATH。
MinGW-w64 是外部构建前置依赖，仓库脚本不会下载或安装编译器；可安装 MSYS2 x64 MinGW 工具链或等效发行版，并让 `gcc.exe`、`g++.exe`、`mingw32-make.exe` 可从原生 PowerShell 找到。生成的发布包会携带 MinGW 运行库，目标机器无需安装编译工具链。
以下命令在仓库根目录执行，每一步成功后再继续。

## 1. 安装第三方库

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File build_opencv_with_contrib.ps1 -Jobs 8
powershell -NoProfile -ExecutionPolicy Bypass -File UI/build_qt5.ps1 -Toolchain MinGW -Jobs 8
```

Qt 启用桌面 OpenGL，关闭 EGL/ANGLE；请安装显卡厂商驱动，无需额外安装 EGL 开发库。
OpenCV、Qt 分别安装到 `3rdparty/opencv`、`3rdparty/qt5`，无需系统 Qt。
成功后自动清理下载压缩包；OpenCV 同时清理本次临时构建目录，Qt 保留源码和构建缓存。
Qt 构建缓存按源码、安装目录和编译器身份隔离；移动仓库或切换编译器后脚本会新建对应构建目录，旧缓存保留。OpenCV、Qt 和项目必须使用同一套 x64 工具链；发布包会携带应用运行所需 DLL，目标机器无需安装 Qt 或 MinGW。
失败时保留文件供排查。两个脚本均支持 `-InstallDir`。

## 2. 编译

先配置工程：

确保第 1 步已成功安装 Qt，再配置并编译；如果 Qt 配置失败，CMake 会在这里因找不到 `Qt5Config.cmake` 而停止。

```powershell
$root = $PWD.Path
# 自动定位 MinGW bin 目录（确保优先于可能存在的其他 GCC），或手动显式指定
$mingw = Split-Path -Parent (Get-Command gcc.exe).Source
$env:PATH = "$mingw;$env:PATH"
$ocv = Get-ChildItem 3rdparty/opencv -Recurse -Filter OpenCVConfig.cmake | Select-Object -First 1
cmake -S . -B build-mingw -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_C_COMPILER=$mingw/gcc.exe" "-DCMAKE_CXX_COMPILER=$mingw/g++.exe" `
  "-DCMAKE_MAKE_PROGRAM=$mingw/mingw32-make.exe" `
  "-DOpenCV_DIR=$($ocv.Directory.FullName)" `
  "-DQt5_DIR=$root/3rdparty/qt5/lib/cmake/Qt5" -DBUILD_QT_CLIENT=ON
```

已有构建若选中了其他 GCC，请先删除 `build-mingw` 后重新配置。

配置成功后，单独执行编译：

```powershell
cmake --build build-mingw --parallel 8
```

构建后自动将 OpenCV、Qt、MinGW 运行库和 Qt 插件复制到程序目录。

## 3. 运行与验证

在仓库根目录单独执行自动验证：

```powershell
Push-Location build-mingw
ctest --output-on-failure
Pop-Location
```

CTest 验证 11 次训练、26 次推理及 Qt 启动。编译时已部署运行库，无需额外设置 PATH。

单独启动界面程序：

```powershell
.\build-mingw\UI\shape_match_qt.exe
```

CLI 位于 `build-mingw/train.exe`、`build-mingw/inference.exe`；样例参数见 [README](../README.md)。

## 4. 打包与运行

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_release.ps1 `
  -Generator "MinGW Makefiles" -BuildDir build-mingw-release
.\dist\edgeMatching-windows\bin\shape_match_qt.exe
```

生成 `dist/edgeMatching-windows` 和同名 ZIP。将整个目录复制或解压到目标机器，
从 `bin` 启动即可，无需安装 Qt、OpenCV 或编译工具。当前为便携包，不生成安装向导。
已在 Windows 10/11 x64 环境配合 MinGW-w64 完成实机全量编译与 CTest 回归验证。

使用 MSVC 时，在 x64 Visual Studio 开发者 PowerShell 中给两个依赖脚本传入
`-Toolchain MSVC`，项目和打包生成器改为 `Visual Studio 17 2022`，项目配置加
`-A x64`，编译及 CTest 加 `--config Release` / `-C Release`。不同工具链使用独立
依赖安装目录与构建目录，不混用二进制。
