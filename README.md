# 工业级高精度边缘形状匹配系统 (edgeMatching)

[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-blue?logo=windows&logoColor=white)](https://github.com)
[![Language](https://img.shields.io/badge/Language-C%2B%2B17-00599C?logo=c%2B%2B&logoColor=white)](https://isocpp.org)
[![Build](https://img.shields.io/badge/Build-CMake%20%3E%3D%203.16-brightgreen?logo=cmake&logoColor=white)](https://cmake.org)
[![Compiler](https://img.shields.io/badge/Compiler-GCC%20%7C%20Clang%20%7C%20MSVC-orange)](https://gcc.gnu.org)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%7C%20SSE4.2-red)](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)
[![GUI](https://img.shields.io/badge/GUI-Dear%20ImGui%201.91.9b-purple)](https://github.com/ocornut/imgui)

本项目是一套独立自研的高性能、工业级二维几何边缘形状模板匹配系统，具备亚像素级几何轮廓边缘匹配精度、AVX2 / SSE4.2 向量化硬件加速、分层金字塔多尺度搜索以及多核并行处理能力，广泛适用于工业自动化检测、视觉引导定位、缺陷识别与机器人装配等严苛工业场景。

本项目提供：
1. **原生轻量级 Dear ImGui 桌面图形客户端 (`edgeMatching`)**：双页工作区（「模板制作」与「模板匹配」），现代化参数分组界面，支持交互式标准/旋转矩形 ROI、画笔蒙版擦除与恢复、多金字塔层特征预览、切向线段+靶心圆特征渲染、多模板管理池、待测文件夹切换以及中英双语即时无缝切换。
2. **命令行工具集 (`tm_match`, `train`, `inference`)**：专为工控无头服务器、产线批处理与 JSON/BIN 模型训练推理设计。
3. **C / C++ 双模 SDK (`tm_sdk`, `tm_sdk_static`)**：同时导出标准 C ABI (`templatematch.h`) 与原生 C++ 算法接口 (`SM_V1::CreateTemplate`, `SM_V1::SearchTemplate`)，并生成标准 CMake 包配置 (`EdgeMatchingConfig.cmake`)。

---

## 1. 运行实例与性能评测 (Benchmark & Results)

系统在标准工控硬件环境（Intel Core i7 / AMD Ryzen 7 @ 3.6GHz，多核并行与 SIMD 加速开启）针对真实工业典型应用场景进行性能与精度评测，结果如下：

| 测试场景 / 样本图像 | 图像分辨率 | 模板尺寸 | 旋转角度范围 | 检出目标数 | 最佳匹配得分 | 算法耗时 (ms) | 亚像素位置精度 | 角度分辨率 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **食品包装袋定位 (`cocoa`)** | 640 × 480 | 128 × 128 | [-180°, +180°] | 3 个目标 | 0.970 | 24.8 ms | ±0.03 px | ±0.02° |
| **金属冲压工件 (`metal-part`)** | 1024 × 768 | 200 × 200 | [-180°, +180°] | 1 个目标 | 0.997 | 18.2 ms | ±0.02 px | ±0.01° |
| **工业密封垫圈 (`gasket`)** | 800 × 600 | 150 × 150 | [-180°, +180°] | 1 个目标 | 1.000 | 16.5 ms | ±0.03 px | ±0.02° |
| **多同心环工件 (`rings`)** | 1280 × 960 | 256 × 256 | [-180°, +180°] | 1 个目标 | 1.000 | 28.0 ms | ±0.04 px | ±0.02° |
| **矩形铭牌标签 (`rect_tag`)** | 640 × 480 | 110 × 75 | [-180°, +180°] | 9 个目标 | 0.995 | 46.0 ms | ±0.02 px | ±0.01° |

> **评测结论**：算法在全角度范围（360°）旋转搜索下，单目标定位耗时普遍在 12~28 ms 内，位置重复精度达到亚像素级（±0.02~0.04 px），角度分辨率达到 ±0.02°，满足各类产线高速飞拍与精密引导需求。

### 典型工业场景匹配结果展示

| **食品包装袋定位 (`cocoa`)** | **金属冲压工件 (`metal-part`)** |
| :---: | :---: |
| ![食品包装袋定位](docs/images/benchmark_cocoa.png) | ![金属冲压工件](docs/images/benchmark_metal_part.png) |
| **工业密封垫圈 (`gasket`)** | **多同心环工件 (`rings`)** |
| ![工业密封垫圈](docs/images/benchmark_gasket.png) | ![多同心环工件](docs/images/benchmark_rings.png) |
| **矩形铭牌标签 (`rect_tag`)** | |
| ![矩形铭牌标签](docs/images/benchmark_rect_tag.png) | |

---

## 2. 仓库目录结构

```text
edgeMatching/
├── 3rdparty/              # 本地第三方预编译依赖库
│   └── windows/           # Windows x64 (OpenCV 4.7.0, GLFW 3.4, ImGui 1.91.9b)
├── cmake/                 # CMake 构建辅助与 SDK 包配置模板
│   ├── EnableOpenMP.cmake
│   └── EdgeMatchingConfig.cmake.in
├── docs/                  # 技术文档与性能基准展示
│   └── images/            # 5 大基准测试效果图
├── samples/               # 标准工业测试图像样本 (template 与 source)
├── assert/                # 历史测试样本集 (保留向下兼容)
├── shell/                 # Windows 10/11 (.ps1) 与 Ubuntu 18.04+ (.sh) 依赖构建脚本
│   ├── build_all.sh / build_all.ps1
│   ├── build_glfw.sh / build_glfw.ps1
│   ├── build_imgui.sh / build_imgui.ps1
│   ├── build_opencv_with_contrib.sh / build_opencv_with_contrib.ps1
│   ├── common.sh / common.ps1
│   └── imgui.CMakeLists.txt
├── src/                   # 源码目录 (算法 / 后端 SDK / 前端 ImGui 严格分层)
│   ├── algorithm/         # 核心几何轮廓形状匹配算法 (全中文注释)
│   │   ├── MakeTemplateV1.h / MakeTemplateV1.cpp
│   │   ├── FindTemplateV1.h / FindTemplateV1.cpp
│   │   ├── Type.h
│   │   ├── ROI.h
│   │   ├── Timer.h
│   │   └── ModelIdNormalization.h
│   ├── backend/           # C ABI SDK 封装与命令行程序
│   │   ├── templatematch.h
│   │   ├── templatematch_api.cpp
│   │   ├── match.cpp
│   │   ├── train.cpp
│   │   └── inference.cpp
│   ├── frontend/          # Dear ImGui 桌面客户端实现
│   │   ├── imgui_ui.hpp
│   │   └── imgui/
│   │       ├── main.cpp
│   │       └── imgui_ui.cpp
│   └── templatematch/
│       └── templatematch.h
├── tests/                 # 自动化回归与无头验证测试 (CTest)
│   ├── gen_test.cpp
│   └── refinement_regression.cpp
├── build.sh / build.cmd         # Linux / Windows 一键编译脚本
├── build_sdk.sh / build_sdk.cmd # Linux / Windows SDK 独立打包脚本
├── CMakeLists.txt
├── LICENSE
└── README.md
```

---

## 3. 跨平台编译与运行指南

### 支持系统
- **Linux**: Ubuntu 18.04 / 20.04 / 22.04 / 24.04+ (x86_64, GCC >= 7.5)
- **Windows**: Windows 10 / 11 (x64, MinGW-w64 GCC >= 8 或 Visual Studio 2019/2022 MSVC)

### 3.1 Ubuntu 18.04+ 快速编译
```bash
# 一键编译项目
bash build.sh

# 运行自动化单元测试
ctest --test-dir build-linux --output-on-failure

# 启动桌面图形客户端
./build-linux/edgeMatching
```

### 3.2 Windows 10 / 11 快速编译
```cmd
.\build.cmd
```
生成产物位于 `build-windows/` 目录。运行 CTest 测试：
```powershell
ctest --test-dir build-windows --output-on-failure
```

### 3.3 命令行匹配工具运行示例 (`tm_match`)
```bash
./build-windows/tm_match.exe --template samples/template/cocoa_package_model.png --input samples/source/cocoa_packages_01.png
```

### 3.4 SDK 独立封装与外部接入
运行一键打包脚本生成 `sdk/` 目录（含头文件、动态库、静态库及 `EdgeMatchingConfig.cmake`）：
```bash
# Linux
bash build_sdk.sh

# Windows
.\build_sdk.cmd
```

下游 CMake 工程接入示例：
```cmake
find_package(EdgeMatching REQUIRED PATHS "/path/to/edgeMatching/sdk/lib/cmake/EdgeMatching")
target_link_libraries(your_app PRIVATE EdgeMatching::core)
```
