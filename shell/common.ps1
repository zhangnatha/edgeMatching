$ErrorActionPreference='Stop'
$RepoRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$ThirdParty=Join-Path $RepoRoot '3rdparty'
$env:PATH=((Split-Path (Get-Command cmake.exe).Source -Parent)+';'+$env:PATH)
function Invoke-Checked([string]$File,[string[]]$Arguments) {
    & $File @Arguments
    if($LASTEXITCODE -ne 0){throw "$File failed: $LASTEXITCODE"}
}
function Get-Source([string]$Name,[string]$Version,[string]$Url) {
    $parent=Join-Path $ThirdParty 'src'
    $target=Join-Path $parent "$Name-$Version"
    if(-not(Test-Path -LiteralPath $target)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
        $archive=Join-Path $parent "$Name-$Version.tar.gz"
        if(-not(Test-Path -LiteralPath $archive)) {
            Invoke-Checked 'curl.exe' @('-k','-fL','--retry','3','--connect-timeout','30',$Url,'-o',"$archive.part")
            Move-Item -LiteralPath "$archive.part" -Destination $archive
        }
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Invoke-Checked 'tar.exe' @('-xzf',$archive,'--strip-components=1','-C',$target)
    }
    return $target
}
function Write-BuildRecord([string]$Prefix,[string]$Name,[string]$Version) {
    @{name=$Name;version=$Version;source='official source';compiler=(& g++.exe --version | Select-Object -First 1);date=(Get-Date -Format o)} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Prefix 'source-build.json') -Encoding utf8
}
function Remove-Source([string]$Name,[string]$Version) {
    $parent=Join-Path $ThirdParty 'src'
    $target=Join-Path $parent "$Name-$Version"
    $archive=Join-Path $parent "$Name-$Version.tar.gz"
    $part=Join-Path $parent "$Name-$Version.tar.gz.part"
    if(Test-Path -LiteralPath $target){ Remove-Item -LiteralPath $target -Recurse -Force }
    if(Test-Path -LiteralPath $archive){ Remove-Item -LiteralPath $archive -Force }
    if(Test-Path -LiteralPath $part){ Remove-Item -LiteralPath $part -Force }
}
function Remove-Build([string]$BuildDir) {
    if(Test-Path -LiteralPath $BuildDir){ Remove-Item -LiteralPath $BuildDir -Recurse -Force }
}
