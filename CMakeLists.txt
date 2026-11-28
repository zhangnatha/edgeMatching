cmake_minimum_required(VERSION 3.16)
project(edgeMatching VERSION 1.0.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Build configuration options
option(BUILD_SHARED_LIBS "Build the SDK as a shared library" ON)
option(TM_BUILD_GUI "Build Dear ImGui desktop client" ON)
option(TM_BUILD_CLI "Build image matching command line programs" ON)
option(TM_ENABLE_AVX2 "Require AVX2/FMA at compile time on target CPU" OFF)
option(TM_ENABLE_OPENMP "Enable OpenMP parallel matching" ON)
option(TM_BUNDLE_RUNTIME "Collect third-party runtime libraries on install" ON)
option(SHAPE_MATCH_VISUALIZE_COARSE "Show coarse matching candidates while inference runs" OFF)
option(SHAPE_MATCH_VISUALIZE_FINE "Show each coarse-to-fine refinement step" OFF)

# -----------------------------------------------------------------------------
# Local 3rdparty dependency discovery (Ubuntu 18.04+ & Windows 10/11)
# -----------------------------------------------------------------------------
if(WIN32)
  set(TM_LOCAL_PLATFORM windows)
else()
  set(TM_LOCAL_PLATFORM linux)
endif()
set(TM_LOCAL_PREFIX "${PROJECT_SOURCE_DIR}/3rdparty/${TM_LOCAL_PLATFORM}")
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)
set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY OFF)
if(EXISTS "${TM_LOCAL_PREFIX}/opencv")
  list(PREPEND CMAKE_PREFIX_PATH "${TM_LOCAL_PREFIX}/opencv" "${TM_LOCAL_PREFIX}/opencv/lib/cmake/opencv4")
endif()
if(EXISTS "${TM_LOCAL_PREFIX}/glfw")
  list(PREPEND CMAKE_PREFIX_PATH "${TM_LOCAL_PREFIX}/glfw")
endif()
if(EXISTS "${TM_LOCAL_PREFIX}/imgui")
  list(PREPEND CMAKE_PREFIX_PATH "${TM_LOCAL_PREFIX}/imgui")
endif()

# -----------------------------------------------------------------------------
# Compiler and platform settings
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
find_package(Threads REQUIRED)
if(EXISTS "${TM_LOCAL_PREFIX}/opencv")
  find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs calib3d highgui CONFIG
    NO_DEFAULT_PATH PATHS "${TM_LOCAL_PREFIX}/opencv" "${TM_LOCAL_PREFIX}/opencv/lib/cmake/opencv4")
else()
  find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs calib3d highgui)
endif()

if(TM_ENABLE_OPENMP)
  find_package(OpenMP QUIET)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableOpenMP.cmake")
endif()

# -----------------------------------------------------------------------------
# Core SDK Libraries: tm_sdk (EdgeMatching::core) & tm_sdk_static (EdgeMatching::core_static)
# -----------------------------------------------------------------------------
set(TM_CORE_SOURCES
  src/algorithm/MakeTemplateV1.cpp
  src/algorithm/FindTemplateV1.cpp)

# Shared SDK library
add_library(tm_sdk SHARED ${TM_CORE_SOURCES} src/backend/templatematch_api.cpp)
add_library(EdgeMatching::core ALIAS tm_sdk)
add_library(ShapeMatch::core ALIAS tm_sdk)
set_target_properties(tm_sdk PROPERTIES
  OUTPUT_NAME templatematch
  EXPORT_NAME core
  VERSION ${PROJECT_VERSION}
  SOVERSION 1
  WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(tm_sdk PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/templatematch>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/algorithm>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/templatematch>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/edgematching>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/shapesearch>
  PRIVATE src/backend ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tm_sdk PUBLIC ${OpenCV_LIBS} Threads::Threads)
target_compile_definitions(tm_sdk PRIVATE
  TM_BUILDING_LIBRARY
  SHAPE_MATCH_VISUALIZE_COARSE=$<BOOL:${SHAPE_MATCH_VISUALIZE_COARSE}>
  SHAPE_MATCH_VISUALIZE_FINE=$<BOOL:${SHAPE_MATCH_VISUALIZE_FINE}>)
if(MINGW)
  target_link_options(tm_sdk PRIVATE "-Wl,--export-all-symbols")
endif()
if(TM_ENABLE_OPENMP)
  shape_match_enable_openmp(tm_sdk)
endif()
if(MSVC)
  target_compile_options(tm_sdk PRIVATE /O2 /utf-8 /Zc:__cplusplus)
  if(TM_ENABLE_AVX2)
    target_compile_options(tm_sdk PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(tm_sdk PRIVATE -O3)
  if(TM_ENABLE_AVX2)
    target_compile_options(tm_sdk PRIVATE -mavx2 -mfma)
  endif()
endif()

# Static SDK library
add_library(tm_sdk_static STATIC ${TM_CORE_SOURCES} src/backend/templatematch_api.cpp)
add_library(EdgeMatching::core_static ALIAS tm_sdk_static)
add_library(ShapeMatch::core_static ALIAS tm_sdk_static)
set_target_properties(tm_sdk_static PROPERTIES
  OUTPUT_NAME templatematch_static
  EXPORT_NAME core_static)
target_include_directories(tm_sdk_static PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/templatematch>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/algorithm>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/templatematch>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/edgematching>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/shapesearch>
  PRIVATE src/backend ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tm_sdk_static PUBLIC ${OpenCV_LIBS} Threads::Threads)
target_compile_definitions(tm_sdk_static PUBLIC TM_STATIC
  PRIVATE
  SHAPE_MATCH_VISUALIZE_COARSE=$<BOOL:${SHAPE_MATCH_VISUALIZE_COARSE}>
  SHAPE_MATCH_VISUALIZE_FINE=$<BOOL:${SHAPE_MATCH_VISUALIZE_FINE}>)
if(TM_ENABLE_OPENMP)
  shape_match_enable_openmp(tm_sdk_static)
endif()
if(MSVC)
  target_compile_options(tm_sdk_static PRIVATE /O2 /utf-8 /Zc:__cplusplus)
  if(TM_ENABLE_AVX2)
    target_compile_options(tm_sdk_static PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(tm_sdk_static PRIVATE -O3)
  if(TM_ENABLE_AVX2)
    target_compile_options(tm_sdk_static PRIVATE -mavx2 -mfma)
  endif()
endif()

# -----------------------------------------------------------------------------
# Desktop Dear ImGui Client & CLI Executables (Qt-free)
# -----------------------------------------------------------------------------
if(TM_BUILD_GUI)
  if(EXISTS "${TM_LOCAL_PREFIX}/glfw/lib/cmake/glfw3")
    find_package(glfw3 CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${TM_LOCAL_PREFIX}/glfw/lib/cmake/glfw3")
  else()
    find_package(glfw3 3.3 CONFIG REQUIRED)
  endif()
  if(EXISTS "${TM_LOCAL_PREFIX}/imgui/lib/cmake/imgui")
    find_package(imgui CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${TM_LOCAL_PREFIX}/imgui/lib/cmake/imgui")
  else()
    find_package(imgui CONFIG REQUIRED)
  endif()

  add_executable(edgeMatching src/frontend/imgui/main.cpp src/frontend/imgui/imgui_ui.cpp)
  target_include_directories(edgeMatching PRIVATE ${OpenCV_INCLUDE_DIRS} src src/frontend)
  target_link_libraries(edgeMatching PRIVATE tm_sdk ${OpenCV_LIBS} imgui::imgui)
  if(MSVC)
    target_compile_options(edgeMatching PRIVATE /O2 /utf-8 /Zc:__cplusplus)
  endif()
  if(WIN32)
    target_link_libraries(edgeMatching PRIVATE comdlg32 shell32 ole32)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/samples")
    add_custom_command(TARGET edgeMatching POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/samples"
        "$<TARGET_FILE_DIR:edgeMatching>/samples"
      COMMENT "Copying samples directory next to edgeMatching")
    add_custom_target(sync_samples ALL
      COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/samples"
        "$<TARGET_FILE_DIR:edgeMatching>/samples"
      DEPENDS edgeMatching
      COMMENT "Syncing samples directory next to edgeMatching")
  endif()
  install(TARGETS edgeMatching RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/samples")
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/samples"
    DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(TM_BUILD_CLI)
  add_executable(tm_match src/backend/match.cpp)
  target_include_directories(tm_match PRIVATE ${OpenCV_INCLUDE_DIRS} src src/templatematch)
  target_link_libraries(tm_match PRIVATE tm_sdk ${OpenCV_LIBS})

  add_executable(train src/backend/train.cpp)
  target_include_directories(train PRIVATE ${OpenCV_INCLUDE_DIRS} src/algorithm)
  target_link_libraries(train PRIVATE tm_sdk ${OpenCV_LIBS})

  add_executable(inference src/backend/inference.cpp)
  target_include_directories(inference PRIVATE ${OpenCV_INCLUDE_DIRS} src/algorithm)
  target_link_libraries(inference PRIVATE tm_sdk ${OpenCV_LIBS})

  if(MSVC)
    target_compile_options(tm_match PRIVATE /O2 /utf-8 /Zc:__cplusplus)
    target_compile_options(train PRIVATE /O2 /utf-8 /Zc:__cplusplus)
    target_compile_options(inference PRIVATE /O2 /utf-8 /Zc:__cplusplus)
  endif()
  install(TARGETS tm_match train inference RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# -----------------------------------------------------------------------------
# Development Build Runtime DLL Deployment (Windows)
# -----------------------------------------------------------------------------
if(WIN32)
  file(GLOB TM_OPENCV_DLLS
    "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/windows/opencv/bin/*.dll"
    "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/windows/opencv/x64/mingw/bin/*.dll")
  get_filename_component(TM_COMPILER_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
  file(GLOB TM_TOOLCHAIN_DLLS
    "${TM_COMPILER_BIN}/libgcc_*.dll"
    "${TM_COMPILER_BIN}/libstdc++*.dll"
    "${TM_COMPILER_BIN}/libwinpthread*.dll"
    "${TM_COMPILER_BIN}/libgomp*.dll"
    "${TM_COMPILER_BIN}/libatomic*.dll")
  set(TM_DEPLOY_DLLS ${TM_OPENCV_DLLS} ${TM_TOOLCHAIN_DLLS})

  if(TM_DEPLOY_DLLS)
    foreach(tgt edgeMatching tm_match train inference)
      if(TARGET ${tgt})
        add_custom_command(TARGET ${tgt} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TM_DEPLOY_DLLS} $<TARGET_FILE_DIR:${tgt}>
          COMMENT "Deploying runtime DLLs to ${tgt} directory for standalone execution")
      endif()
    endforeach()
  endif()
endif()

# -----------------------------------------------------------------------------
# SDK Installation & Export Rules
# -----------------------------------------------------------------------------
install(TARGETS tm_sdk tm_sdk_static EXPORT EdgeMatchingTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

install(FILES src/backend/templatematch.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/templatematch)
install(FILES src/backend/templatematch.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES
  src/algorithm/MakeTemplateV1.h
  src/algorithm/FindTemplateV1.h
  src/algorithm/Type.h
  src/algorithm/ROI.h
  src/algorithm/Timer.h
  src/algorithm/ModelIdNormalization.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/edgematching)

install(EXPORT EdgeMatchingTargets
  FILE EdgeMatchingTargets.cmake
  NAMESPACE EdgeMatching::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EdgeMatching)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EdgeMatchingConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeMatchingConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EdgeMatching)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeMatchingConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeMatchingConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeMatchingConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EdgeMatching)

if(TM_BUNDLE_RUNTIME)
  if(WIN32 AND EXISTS "${TM_LOCAL_PREFIX}/opencv/x64")
    file(GLOB _opencv_dlls "${TM_LOCAL_PREFIX}/opencv/x64/*/bin/*.dll" "${TM_LOCAL_PREFIX}/opencv/bin/*.dll")
    if(_opencv_dlls)
      install(FILES ${_opencv_dlls} DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
  elseif(UNIX AND NOT APPLE AND EXISTS "${TM_LOCAL_PREFIX}/opencv/lib")
    file(GLOB _opencv_sos
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_core.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_imgproc.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_imgcodecs.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_calib3d.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_highgui.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_features2d.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_flann.so*"
      "${TM_LOCAL_PREFIX}/opencv/lib/libopencv_videoio.so*")
    if(_opencv_sos)
      install(FILES ${_opencv_sos} DESTINATION ${CMAKE_INSTALL_LIBDIR})
    endif()
  endif()
endif()

# -----------------------------------------------------------------------------
# Testing (CTest)
# -----------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
  add_executable(gen_test tests/gen_test.cpp)
  target_include_directories(gen_test PRIVATE ${OpenCV_INCLUDE_DIRS} src src/templatematch)
  target_link_libraries(gen_test PRIVATE tm_sdk ${OpenCV_LIBS})
  add_test(NAME gen_test COMMAND gen_test)

  add_executable(refinement_regression tests/refinement_regression.cpp)
  target_include_directories(refinement_regression PRIVATE ${OpenCV_INCLUDE_DIRS} src/algorithm)
  target_link_libraries(refinement_regression PRIVATE tm_sdk ${OpenCV_LIBS})
  add_test(NAME refinement_regression COMMAND refinement_regression "${CMAKE_CURRENT_BINARY_DIR}/refinement_model.json")
  set_tests_properties(refinement_regression PROPERTIES TIMEOUT 60 ENVIRONMENT "OMP_THREAD_LIMIT=4")

  set(TEST_TPL_IMG "${CMAKE_CURRENT_SOURCE_DIR}/samples/template/cocoa_package_model.png")
  set(TEST_SRC_IMG "${CMAKE_CURRENT_SOURCE_DIR}/samples/source/cocoa_packages_03.png")
  set(TEST_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/source")
  if(NOT EXISTS "${TEST_TPL_IMG}" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/samples/m1.png")
    set(TEST_TPL_IMG "${CMAKE_CURRENT_SOURCE_DIR}/samples/m1.png")
    set(TEST_SRC_IMG "${CMAKE_CURRENT_SOURCE_DIR}/samples/src1_2_3.bmp")
    set(TEST_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples")
  endif()

  if(TM_BUILD_CLI)
    add_test(NAME cli_help COMMAND tm_match --help)
    add_test(NAME cli_match COMMAND tm_match
      --template "${TEST_TPL_IMG}"
      --input "${TEST_SRC_IMG}"
      --output ${CMAKE_CURRENT_BINARY_DIR}/test_cli_out.png)
  endif()

  if(TM_BUILD_GUI)
    add_test(NAME gui_headless_match COMMAND edgeMatching
      --test-pair "${TEST_TPL_IMG};${TEST_SRC_IMG};${CMAKE_CURRENT_BINARY_DIR}/test_gui_out.png"
      --exit-after-run)
    add_test(NAME gui_features_mask_test COMMAND edgeMatching
      --test-features-mask "${TEST_TPL_IMG};${TEST_SRC_IMG}"
      --exit-after-run)
    add_test(NAME gui_folder_nav_test COMMAND edgeMatching
      --test-folder-nav "${TEST_TPL_IMG};${TEST_SRC_DIR}"
      --exit-after-run)
  endif()
endif()
