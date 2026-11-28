param([int]$Jobs=4)
. "$PSScriptRoot/common.ps1"
$source=Get-Source glfw '3.4' 'https://codeload.github.com/glfw/glfw/tar.gz/refs/tags/3.4'
$build=Join-Path $ThirdParty 'build/windows/glfw'; $prefix=Join-Path $ThirdParty 'windows/glfw'
Invoke-Checked cmake.exe @('-S',$source,'-B',$build,'-G','MinGW Makefiles',"-DCMAKE_INSTALL_PREFIX=$prefix",'-DCMAKE_BUILD_TYPE=Release',
    '-DBUILD_SHARED_LIBS=OFF','-DGLFW_BUILD_EXAMPLES=OFF','-DGLFW_BUILD_TESTS=OFF','-DGLFW_BUILD_DOCS=OFF')
Invoke-Checked cmake.exe @('--build',$build,'--parallel',"$Jobs")
Invoke-Checked cmake.exe @('--install',$build)
Write-BuildRecord $prefix 'GLFW' '3.4'
$license=Join-Path $source 'LICENSE.md'
if(Test-Path -LiteralPath $license){
    $licDir=Join-Path $prefix 'share/licenses/glfw'
    New-Item -ItemType Directory -Force $licDir | Out-Null
    Copy-Item $license (Join-Path $licDir 'LICENSE.md') -Force
}
Remove-Build $build
Remove-Source glfw '3.4'
