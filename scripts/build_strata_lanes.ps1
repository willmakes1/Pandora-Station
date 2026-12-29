# Build an isolated Qwen4 Strata CUDA engine from the patched v0.2.34 checkout.
# Does not install, launch, or replace the running engine. Pass -Architectures
# '80-real;86-real;89-real;120-real;86-virtual' for a wider CUDA 12.9 build.
[CmdletBinding()]
param(
    [string]$SourceDir = "$PSScriptRoot\..\tmp\strata-v234-lanes-src",
    [string]$BuildDir = "$PSScriptRoot\..\tmp\lanes-build\main",
    [string]$CudaRoot = "$PSScriptRoot\..\user_data\runtime\dory2\cuda129",
    [ValidatePattern('^\d+(?:-(?:real|virtual))?(?:;\d+(?:-(?:real|virtual))?)*$')]
    [string]$Architectures = '86',
    [ValidateRange(1,32)][int]$Jobs = 4,
    [switch]$Check,
    [ValidatePattern('^(GPU-[0-9a-fA-F-]+|[0-9]+)$')][string]$SamplingDevice
)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path -LiteralPath $SourceDir).Path
if (Test-Path -LiteralPath "$Source\engine\src\program\generate.cpp") {
    $Source = "$Source\engine"
}
if (-not (Test-Path -LiteralPath "$Source\src\program\generate.cpp") -or
    -not (Select-String -LiteralPath "$Source\CMakeLists.txt" -Pattern 'project\(strata VERSION 0\.1\.84\b' -Quiet)) {
    throw 'Expected the v0.2.34 Strata checkout or its engine directory.'
}
if (-not (Test-Path -LiteralPath "$Source\include\strata\spec\pandora_lanes.hpp") -or
    -not (Select-String -LiteralPath "$Source\src\program\generate.cpp" -SimpleMatch 'strata/spec/pandora_lanes.hpp' -Quiet)) {
    throw 'Apply the Pandora Shared Lanes patch to this checkout before building.'
}
$BuildDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDir)
$CudaRoot = (Resolve-Path -LiteralPath $CudaRoot).Path
$Nvcc = (Resolve-Path -LiteralPath "$CudaRoot\bin\nvcc.exe").Path
if (-not ((& $Nvcc --version) -match 'release 12\.9,')) {
    throw 'Pass -CudaRoot pointing at a CUDA 12.9 toolkit to match the Strata runtime.'
}
$Cmake = (Get-Command cmake.exe -CommandType Application).Source
$WhereVS = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$VS = & $WhereVS -latest -products '*' -version '[17,18)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $VS) { throw 'Install the x64 C++ tools for Visual Studio 2022.' }
$Vcvars = (Resolve-Path -LiteralPath "$VS\VC\Auxiliary\Build\vcvars64.bat").Path
$Ninja = "$VS\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path -LiteralPath $Ninja)) {
    $Ninja = (Get-Command ninja.exe -CommandType Application).Source
}
# Scope the compiler environment to this invocation, even when called from PowerShell.
$Before = [Environment]::GetEnvironmentVariables('Process')
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:PATH"
    $Vars = & $env:ComSpec /d /c "call ""$Vcvars"" >nul && set"
    if ($LASTEXITCODE) { throw 'Could not load the x64 Visual Studio environment.' }
    foreach ($Line in $Vars) {
        if ($Line -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
        }
    }
    $env:CUDA_PATH = $CudaRoot
    $env:PATH = "$CudaRoot\bin;$env:PATH"
    $Configure = @(
        '-S', $Source, '-B', $BuildDir, '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=$Ninja", "-DCMAKE_CUDA_COMPILER:FILEPATH=$Nvcc",
        "-DCUDAToolkit_ROOT:PATH=$CudaRoot", "-DCMAKE_CUDA_ARCHITECTURES=$Architectures",
        '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_GEOMETRY=q4_lite',
        '-DSTRATA_BUILD_TESTS=OFF', '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_PORTABLE=ON',
        '-DSTRATA_BUILD_HY4_FLASH=ON', '-DSTRATA_WINDOW_MAX_T=16', '-DSTRATA_KEEP_SYMBOLS=ON'
    )
    & $Cmake @Configure
    if ($LASTEXITCODE) { throw 'Strata CUDA configuration failed.' }
    & $Cmake --build $BuildDir --target strata --parallel $Jobs
    if ($LASTEXITCODE) { throw 'Strata CUDA compilation failed.' }
    if ($Check -or $SamplingDevice) {
        Push-Location -LiteralPath $BuildDir
        try {
            $Flags = @('/nologo', '/EHsc', '/std:c++20', '/MT', '/utf-8', '/O2', "/I$Source\include")
            $V2 = Test-Path -LiteralPath "$Source\include\strata\spec\lanes_v2.hpp"
            $Checks = @('test_shared_prefetch', 'test_pandora_lanes')
            if ($V2) { $Checks += @('test_lane_experts', 'test_lane_block', 'test_lane_v2') }
            foreach ($Test in $Checks) {
                & cl.exe @Flags "$Source\tests\qwen4\$Test.cpp"
                if ($LASTEXITCODE) { throw "Failed to compile $Test" }
                & ".\$Test.exe"
                if ($LASTEXITCODE) { throw "Failed $Test" }
            }
            if ($SamplingDevice) {
                $env:CUDA_VISIBLE_DEVICES = $SamplingDevice
                & cl.exe @Flags "/I$CudaRoot\include" "$PSScriptRoot\..\native\strata_lanes\test_sampling.cpp" `
                    'CMakeFiles\strata_kernels.dir\src\kernels\cuda\sampler.cu.obj' "$CudaRoot\lib\x64\cudart_static.lib"
                if ($LASTEXITCODE) { throw 'Failed to compile sampler check.' }
                & '.\test_sampling.exe'
                if ($LASTEXITCODE) { throw 'Failed sampler parity check.' }
                if ($V2) {
                    $CudaLib = "$CudaRoot\lib\x64\cudart_static.lib"
                    $Sampler = 'CMakeFiles\strata_kernels.dir\src\kernels\cuda\sampler.cu.obj'
                    & cl.exe @Flags "/I$CudaRoot\include" "$PSScriptRoot\..\native\strata_lanes\test_block_cuda.cpp" $Sampler $CudaLib
                    if ($LASTEXITCODE) { throw 'Failed to compile V2 block verifier check.' }
                    & '.\test_block_cuda.exe'
                    if ($LASTEXITCODE) { throw 'Failed V2 block verifier check.' }
                    & cl.exe @Flags "/I$CudaRoot\include" "$Source\tests\qwen4\test_df2_lane_q.cpp" 'strata_kernels.lib' $CudaLib
                    if ($LASTEXITCODE) { throw 'Failed to compile DFlash2 proposal check.' }
                    & '.\test_df2_lane_q.exe'
                    if ($LASTEXITCODE) { throw 'Failed DFlash2 proposal check.' }
                    if (Test-Path -LiteralPath "$Source\include\strata\kernels\lane_moe.hpp") {
                        & cl.exe @Flags "/I$CudaRoot\include" "$Source\tests\qwen4\test_lane_topk.cpp" $Sampler $CudaLib
                        if ($LASTEXITCODE) { throw 'Failed to compile V3 top-k check.' }
                        & '.\test_lane_topk.exe'
                        if ($LASTEXITCODE) { throw 'Failed V3 top-k check.' }
                        $ExpertLibs = @('strata_kernels.lib', 'strata_core.lib', 'strata_kernels_cpu.lib',
                                        'strata_pf_fp4.lib', 'strata_zstd_dec.lib', 'strata_quant.lib')
                        & cl.exe @Flags "/I$CudaRoot\include" "$Source\tests\qwen4\test_lane_moe.cpp" @ExpertLibs $CudaLib
                        if ($LASTEXITCODE) { throw 'Failed to compile V3 MoE check.' }
                        & '.\test_lane_moe.exe'
                        if ($LASTEXITCODE) { throw 'Failed V3 MoE check.' }
                    }
                }
            }
        } finally { Pop-Location }
    }
    Get-FileHash -LiteralPath "$BuildDir\strata.exe" -Algorithm SHA256
} finally {
    $Names = @([Environment]::GetEnvironmentVariables('Process').Keys) + @($Before.Keys)
    foreach ($Key in $Names) {
        if ($Before[$Key] -cne [Environment]::GetEnvironmentVariable($Key, 'Process')) {
            [Environment]::SetEnvironmentVariable($Key, $Before[$Key], 'Process')
        }
    }
}
