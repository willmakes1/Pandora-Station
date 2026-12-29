# Focused CPU-only checks against the locally built engine libraries. No model or GPU.
[CmdletBinding()]
param([string]$BuildDir = "$PSScriptRoot\..\tmp\lanes-build\main",
      [string]$SourceDir = "$PSScriptRoot\..\tmp\strata-v234-lanes-src\engine")
$ErrorActionPreference = 'Stop'
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path
$SourceDir = (Resolve-Path -LiteralPath $SourceDir).Path
$WhereVS = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$VS = & $WhereVS -latest -products '*' -version '[17,18)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $VS) { throw 'Visual Studio 2022 C++ tools are required.' }
$Vcvars = (Resolve-Path -LiteralPath "$VS\VC\Auxiliary\Build\vcvars64.bat").Path
$Before = [Environment]::GetEnvironmentVariables('Process')
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:PATH"
    $Vars = & $env:ComSpec /d /c "call ""$Vcvars"" >nul && set"
    if ($LASTEXITCODE) { throw 'Compiler setup failed.' }
    foreach ($Line in $Vars) {
        if ($Line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
    }
    Push-Location -LiteralPath $BuildDir
    try {
        # These flags and the generated geometry must match the pool library ABI.
        $Flags = @('/nologo', '/EHsc', '/std:c++20', '/MT', '/utf-8', '/O2',
                   '/DSTRATA_OWN_CPU_QUANT=1', '/DSTRATA_HAVE_Q4S=1', '/DSTRATA_NATIVE_EXPERTS=1',
                   '/DSTRATA_Q4_OPT=1', '/DSTRATA_VERIFY_MAX_T=16',
                   "/I$BuildDir\strata_geometry", "/I$SourceDir\include")
        $Libs = @('strata_kernels_cpu.lib', 'strata_core.lib', 'strata_quant.lib', 'strata_zstd_dec.lib')
        foreach ($Test in @('test_pool_prefetch_ids', 'test_coordinated_prefetch')) {
            $TestSource = "$SourceDir\tests\qwen4\$Test.cpp"
            if (-not (Test-Path -LiteralPath $TestSource)) { throw "Missing $TestSource" }
            & cl.exe @Flags $TestSource @Libs
            if ($LASTEXITCODE) { throw "Could not compile $Test" }
            & ".\$Test.exe"
            if ($LASTEXITCODE) { throw "Failed $Test" }
        }
    } finally { Pop-Location }
} finally {
    $Names = @([Environment]::GetEnvironmentVariables('Process').Keys) + @($Before.Keys)
    foreach ($Key in $Names) {
        if ($Before[$Key] -cne [Environment]::GetEnvironmentVariable($Key, 'Process')) {
            [Environment]::SetEnvironmentVariable($Key, $Before[$Key], 'Process')
        }
    }
}
