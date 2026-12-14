[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$EntryRoot,
    [ValidateSet('menu','launch','profiles','install','repair','setup','speech','enable-wsl')][string]$Action = 'menu',
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA 'PandoraStation'),
    [ValidateRange(1,372)][int]$WorkDiskGiB = 32,
    [string]$DistroName = '',
    [switch]$SkipWorkspace,
    [switch]$NoLaunch,
    [switch]$NoShortcut,
    [switch]$AcceptSoftwareInstall
)
$ErrorActionPreference = 'Stop'
$EntryRoot = [IO.Path]::GetFullPath($EntryRoot)
$isApp = Test-Path -LiteralPath (Join-Path $EntryRoot 'main.py') -PathType Leaf
$app = if ($isApp) { $EntryRoot } else { Join-Path $InstallRoot 'app' }
$python = Join-Path $app '.venv/Scripts/python.exe'

function Invoke-Python([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python setup failed (exit $LASTEXITCODE)." }
}

if ($Action -eq 'menu') {
    Write-Host 'Pandora Station'
    Write-Host '1  Open Pandora Station'
    Write-Host $(if ($isApp) {'2  Set up core Python dependencies'} else {'2  Install Pandora Station and its workspace'})
    if (-not $isApp) { Write-Host '3  Repair an installation' }
    Write-Host '4  Enable WSL (may require a reboot)'
    Write-Host '5  Set up optional stock speech software'
    Write-Host '6  Manage agents (close the agent before sandbox setup or backup)'
    Write-Host '0  Exit'
    $choice = Read-Host 'Choose'
    $Action = switch ($choice) {
        '1' {'launch'}
        '2' {if ($isApp) {'setup'} else {'install'}}
        '3' {if ($isApp) {throw 'Use the installer packet to repair the workspace.'} else {'repair'}}
        '4' {'enable-wsl'}
        '5' {'speech'}
        '6' {'profiles'}
        '0' {return}
        default {throw 'Choose one of the listed numbers.'}
    }
    if ($choice -eq '0') { return }
}

switch ($Action) {
    'profiles' {
        $pythonw = Join-Path $app '.venv/Scripts/pythonw.exe'
        if (-not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
            throw 'Set up Pandora Station first, then choose Manage agents.'
        }
        Start-Process -FilePath $pythonw -ArgumentList '-m','pandora.agent_profiles_ui' -WorkingDirectory $app -WindowStyle Hidden
    }
    'launch' {
        $pythonw = Join-Path $app '.venv/Scripts/pythonw.exe'
        if (-not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
            throw 'Set up Pandora Station first: use Install in the installer packet, or Setup in the source folder.'
        }
        Start-Process -FilePath $pythonw -ArgumentList ('"' + (Join-Path $app 'main.py') + '"') -WorkingDirectory $app -WindowStyle Hidden
    }
    {$_ -in 'install','repair'} {
        if ($isApp) { throw 'Full installation/repair requires the installer ZIP. For core source dependencies, choose Setup.' }
        $options = @{InstallRoot=$InstallRoot; DistroName=$DistroName;
                     SkipWorkspace=$SkipWorkspace; NoLaunch=$NoLaunch; NoShortcut=$NoShortcut;
                     AcceptSoftwareInstall=$AcceptSoftwareInstall; Repair=($Action -eq 'repair')}
        # Preserve omission so Repair reads the existing receipt, not the new-install default.
        if ($PSBoundParameters.ContainsKey('WorkDiskGiB')) { $options.WorkDiskGiB = $WorkDiskGiB }
        & (Join-Path $PSScriptRoot 'Install.ps1') @options
        if (-not $?) { throw 'Installation did not finish.' }
    }
    'setup' {
        if (-not $isApp) { throw 'Setup is for a source folder. Use Install for the installer packet.' }
        Write-Host 'Installs core Python packages in this folder only. No models or optional GPU runtimes.'
        if (-not $AcceptSoftwareInstall -and (Read-Host 'Type INSTALL CORE to approve downloads') -cne 'INSTALL CORE') { return }
        Set-Location -LiteralPath $app
        if (-not (Test-Path -LiteralPath $python)) {
            $launcher = Get-Command py -ErrorAction SilentlyContinue
            if ($launcher) {
                Invoke-Python $launcher.Source @('-3.13','-m','venv',(Join-Path $app '.venv'))
            } else {
                $base = Get-Command python -ErrorAction Stop
                Invoke-Python $base.Source @('-c','import sys; assert sys.version_info[:2] == (3,13) and sys.maxsize > 2**32, "Install Python 3.13 x64 first."')
                Invoke-Python $base.Source @('-m','venv',(Join-Path $app '.venv'))
            }
        }
        Invoke-Python $python @('-m','pip','--isolated','install','-r',(Join-Path $app 'requirements.txt'))
        Write-Host 'Core source setup finished. Use Open Pandora. Full sandbox/native runtime setup uses the installer packet.'
    }
    'speech' {
        & (Join-Path $PSScriptRoot 'setup_stock_voice.ps1') -AppRoot $app
        if (-not $?) { throw 'Stock speech setup did not finish.' }
    }
    'enable-wsl' {
        Write-Host 'Windows may ask for administrator approval and a reboot. Afterwards use Repair in the installer packet.'
        if ((Read-Host 'Type ENABLE WSL to continue') -cne 'ENABLE WSL') { return }
        $process = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32/wsl.exe') -ArgumentList '--install','--no-distribution' -Verb RunAs -Wait -PassThru
        if ($process.ExitCode -notin @(0,3010)) { throw "WSL setup exited with $($process.ExitCode)." }
    }
}
