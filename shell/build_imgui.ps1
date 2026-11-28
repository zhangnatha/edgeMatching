param([int]$Jobs=4)
. "$PSScriptRoot/common.ps1"
$source=Get-Source imgui '1.91.9b' 'https://codeload.github.com/ocornut/imgui/tar.gz/refs/tags/v1.91.9b'
$project=Join-Path $ThirdParty 'src/imgui-cmake'; New-Item -ItemType Directory -Force $project | Out-Null
Copy-Item "$PSScriptRoot/imgui.CMakeLists.txt" "$project/CMakeLists.txt" -Force
$build=Join-Path $ThirdParty 'build/windows/imgui'; $prefix=Join-Path $ThirdParty 'windows/imgui'
Invoke-Checked cmake.exe @('-S',$project,'-B',$build,'-G','MinGW Makefiles',"-DIMGUI_SOURCE=$source", "-DGLFW_PREFIX=$ThirdParty/windows/glfw",
    "-DCMAKE_INSTALL_PREFIX=$prefix",'-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake.exe @('--build',$build,'--parallel',"$Jobs")
Invoke-Checked cmake.exe @('--install',$build)
Write-BuildRecord $prefix 'Dear ImGui' '1.91.9b'
Remove-Build $build
if(Test-Path -LiteralPath $project){ Remove-Item -LiteralPath $project -Recurse -Force }
Remove-Source imgui '1.91.9b'
