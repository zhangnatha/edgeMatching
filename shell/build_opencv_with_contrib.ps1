[CmdletBinding()]
param([ValidateRange(1,64)][int]$Jobs=4)
. "$PSScriptRoot/common.ps1"
$version='4.7.0'
$source=Get-Source 'opencv' $version "https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/$version"
$contrib=Get-Source 'opencv_contrib' $version "https://codeload.github.com/opencv/opencv_contrib/tar.gz/refs/tags/$version"
$build=Join-Path $ThirdParty 'build/windows/opencv'
$prefix=Join-Path $ThirdParty 'windows/opencv'
Invoke-Checked cmake.exe @('-S',$source,'-B',$build,'-G','MinGW Makefiles',"-DCMAKE_INSTALL_PREFIX=$prefix",'-DCMAKE_BUILD_TYPE=Release',
    "-DOPENCV_EXTRA_MODULES_PATH=$contrib/modules",'-DBUILD_LIST=core,imgproc,imgcodecs,calib3d,highgui,ximgproc',
    '-DBUILD_SHARED_LIBS=ON','-DBUILD_TESTS=OFF','-DBUILD_PERF_TESTS=OFF','-DBUILD_EXAMPLES=OFF','-DBUILD_opencv_apps=OFF',
    '-DBUILD_JAVA=OFF','-DBUILD_opencv_python2=OFF','-DBUILD_opencv_python3=OFF','-DBUILD_opencv_gapi=OFF',
    '-DENABLE_PRECOMPILED_HEADERS=OFF','-DWITH_ADE=OFF','-DWITH_IPP=OFF','-DWITH_ITT=OFF','-DWITH_PROTOBUF=OFF','-DWITH_QT=OFF','-DWITH_WIN32UI=OFF',
    '-DWITH_FFMPEG=OFF','-DWITH_MSMF=OFF','-DWITH_OPENCL=OFF','-DWITH_PTHREADS_PF=OFF','-DWITH_OPENMP=ON',
    '-DWITH_TBB=OFF','-DCPU_BASELINE=SSE2','-DCPU_DISPATCH=','-DOPENCV_ENABLE_NONFREE=OFF')
Invoke-Checked cmake.exe @('--build',$build,'--parallel',"$Jobs")
Invoke-Checked cmake.exe @('--install',$build)
Write-BuildRecord $prefix 'OpenCV+contrib' $version
Remove-Build $build
Remove-Source opencv $version
Remove-Source opencv_contrib $version
