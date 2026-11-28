param([int]$Jobs=4)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/common.ps1"
& "$PSScriptRoot/build_opencv_with_contrib.ps1" -Jobs $Jobs
& "$PSScriptRoot/build_glfw.ps1" -Jobs $Jobs
& "$PSScriptRoot/build_imgui.ps1" -Jobs $Jobs
$buildWin=Join-Path $ThirdParty 'build/windows'
if(Test-Path $buildWin){
    if((Get-ChildItem $buildWin | Measure-Object).Count -eq 0){ Remove-Item $buildWin -Force }
}
$buildRoot=Join-Path $ThirdParty 'build'
if(Test-Path $buildRoot){
    if((Get-ChildItem $buildRoot | Measure-Object).Count -eq 0){ Remove-Item $buildRoot -Force }
}
$srcDir=Join-Path $ThirdParty 'src'
if(Test-Path $srcDir){
    if((Get-ChildItem $srcDir | Measure-Object).Count -eq 0){ Remove-Item $srcDir -Force }
}
