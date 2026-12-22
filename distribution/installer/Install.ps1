[CmdletBinding()]
param(
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA 'PandoraStation'),
    [ValidateRange(1,372)][int]$WorkDiskGiB = 32,
    [string]$DistroName = '',
    [switch]$SkipWorkspace,
    [switch]$NoLaunch,
    [switch]$NoShortcut,
    [switch]$AcceptSoftwareInstall,
    [switch]$Repair,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
$PacketRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))

function Get-InstallSha256([string]$LiteralPath) {
    $stream = [IO.File]::OpenRead($LiteralPath)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $algorithm.Dispose(); $stream.Dispose() }
}

function Assert-Packet {
    $manifest = Join-Path $PacketRoot 'FILES.sha256'
    if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { throw 'Extract the complete installer ZIP before running Pandora.cmd.' }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($line in [IO.File]::ReadLines($manifest)) {
        if ($line -notmatch '^([0-9a-f]{64})  ([^\r\n]+)$') { throw 'Invalid package manifest.' }
        $hash, $relative = $Matches[1], $Matches[2]
        if ([IO.Path]::IsPathRooted($relative) -or $relative.Contains(':') -or $relative -match '(^|[\\/])\.\.([\\/]|$)') { throw 'Unsafe package manifest path.' }
        $candidate = [IO.Path]::GetFullPath((Join-Path $PacketRoot $relative))
        if (-not $candidate.StartsWith($PacketRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Package path escapes its root.' }
        if (-not $seen.Add($candidate)) { throw 'Duplicate package manifest path.' }
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { throw "Missing package file: $relative" }
        if ((Get-InstallSha256 $candidate) -ne $hash) { throw "Package checksum mismatch: $relative" }
    }
    foreach ($entry in Get-ChildItem -LiteralPath $PacketRoot -Recurse -Force) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked files/directories are not accepted in the package.' }
        if (-not $entry.PSIsContainer -and $entry.FullName -ne $manifest -and -not $seen.Contains($entry.FullName)) {
            throw "Unlisted package file: $($entry.Name). Use a clean extracted packet."
        }
    }
    Write-Host 'Package hashes and file inventory verified.'
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    # Setup only calls Python here. Packet-side helpers must not leave cache
    # files behind, since a subsequent Repair verifies the entire extraction.
    & $Program -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "A setup step failed (exit $LASTEXITCODE): $Program" }
}

function Assert-NoLinkedAncestor([string]$Path) {
    $cursor = [IO.Path]::GetFullPath($Path)
    while ($cursor) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Installation paths may not traverse junctions or symbolic links.' }
        }
        $parent = [IO.Directory]::GetParent($cursor)
        $cursor = if ($parent) { $parent.FullName } else { $null }
    }
}

function Copy-ReviewedTree([string]$SourceRoot, [string]$DestinationRoot) {
    Assert-NoLinkedAncestor $DestinationRoot
    New-Item -ItemType Directory -Path $DestinationRoot -Force | Out-Null
    foreach ($entry in Get-ChildItem -LiteralPath $SourceRoot -Force) {
        Assert-NoLinkedAncestor (Join-Path $DestinationRoot $entry.Name)
        if ($entry.PSIsContainer) {
            foreach ($member in Get-ChildItem -LiteralPath $entry.FullName -Recurse -Force) {
                $relative = $member.FullName.Substring($SourceRoot.TrimEnd('\').Length).TrimStart('\')
                Assert-NoLinkedAncestor (Join-Path $DestinationRoot $relative)
            }
        }
        Copy-Item -LiteralPath $entry.FullName -Destination $DestinationRoot -Recurse -Force
    }
}

function Write-InstallReceipt([hashtable]$Receipt, [string]$Path) {
    Assert-NoLinkedAncestor $Path
    [IO.File]::WriteAllText($Path, ($Receipt | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
}

function Resolve-RepairWorkDiskGiB([int]$Requested, $Existing, [bool]$Explicit) {
    $stored = 0
    if (-not [int]::TryParse([string]$Existing, [ref]$stored) -or $stored -lt 1 -or $stored -gt 372) {
        throw 'Installation receipt has an invalid work disk size.'
    }
    if ($Explicit -and $Requested -ne $stored) { throw 'Cannot resize an existing work disk during repair.' }
    return $stored
}

function Select-ShortcutPath([string]$Desktop, [string]$Target, [string]$Identity, $Shell) {
    $standard = Join-Path $Desktop 'Pandora Station.lnk'
    if (-not (Test-Path -LiteralPath $standard)) { return $standard }
    Assert-NoLinkedAncestor $standard
    $existing = $Shell.CreateShortcut($standard)
    if ($existing.TargetPath -eq $Target) { return $standard }
    # A second test/install must not repoint another installation's shortcut.
    $alternate = Join-Path $Desktop ("Pandora Station ($Identity).lnk")
    if (Test-Path -LiteralPath $alternate) {
        Assert-NoLinkedAncestor $alternate
        if ($Shell.CreateShortcut($alternate).TargetPath -ne $Target) {
            throw 'A shortcut with this installation identity already belongs to another target.'
        }
    }
    return $alternate
}

Assert-Packet
if ($VerifyOnly) { return }
$bundledWheels = $true
$bundledWorkspace = $true
$runtimeDownloads = @()
$profilePath = Join-Path $PacketRoot 'distribution_profile.json'
if (Test-Path -LiteralPath $profilePath -PathType Leaf) {
    $profile = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
    if ($profile.schema_version -ne 1 -or $profile.bundled_python -ne $true -or
        $profile.bundled_wheels -isnot [bool] -or $profile.bundled_workspace -isnot [bool]) {
        throw 'Unsupported software distribution profile.'
    }
    $bundledWheels = $profile.bundled_wheels
    $bundledWorkspace = $profile.bundled_workspace
    $runtimeDownloads = @($profile.runtime_downloads | Where-Object { $null -ne $_ })
}
$wheelDownloadBytes = [long]0
$workspaceDownloadBytes = [long]0
$runtimeDownloadBytes = [long](($runtimeDownloads | Measure-Object -Property bytes -Sum).Sum)
if (-not $bundledWheels) {
    $pythonManifest = Get-Content -LiteralPath (Join-Path $PacketRoot 'python_manifest.json') -Raw | ConvertFrom-Json
    $wheelDownloadBytes = [long](($pythonManifest.files | Where-Object { $_.path.StartsWith('payloads/wheels/') } | Measure-Object -Property bytes -Sum).Sum)
}
if (-not $bundledWorkspace -and -not $SkipWorkspace) {
    $workspaceManifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'workspace/software-manifest.json') -Raw | ConvertFrom-Json
    $workspaceDownloadBytes = [long](($workspaceManifest.payloads | Measure-Object -Property bytes -Sum).Sum)
}
if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { throw 'This packet supports Windows x64, not ARM64.' }
if ([Environment]::OSVersion.Version.Build -lt 19041) { throw 'Windows build 19041 or later with WSL2 is required.' }
$InstallRoot = [IO.Path]::GetFullPath($InstallRoot)
if ($InstallRoot.StartsWith('\\') -or $InstallRoot.Contains('"')) { throw 'Choose a local installation path without quotes.' }
if ($InstallRoot.TrimEnd('\') -eq [IO.Path]::GetPathRoot($InstallRoot).TrimEnd('\')) { throw 'Choose a dedicated installation directory.' }
if ($InstallRoot -eq $PacketRoot -or $InstallRoot.StartsWith($PacketRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Install outside the extracted handoff packet.' }
Assert-NoLinkedAncestor $InstallRoot
$AppRoot = Join-Path $InstallRoot 'app'
Assert-NoLinkedAncestor $AppRoot
$markerPath = Join-Path $InstallRoot 'pandora-install.json'
Assert-NoLinkedAncestor $markerPath
if (Test-Path -LiteralPath $markerPath) {
    $marker = Get-Content -LiteralPath $markerPath -Encoding UTF8 -Raw | ConvertFrom-Json
    if ($marker.product -ne 'PandoraStation' -or $marker.install_root -ne $InstallRoot) { throw 'Installation marker does not match this directory.' }
    if (-not $Repair) { throw 'An installation exists. Close it and choose Repair in Pandora.cmd, or choose another -InstallRoot.' }
    if (-not $DistroName) { $DistroName = $marker.distro }
    $WorkDiskGiB = Resolve-RepairWorkDiskGiB $WorkDiskGiB $marker.work_disk_gib ($PSBoundParameters.ContainsKey('WorkDiskGiB'))
} elseif ((Test-Path -LiteralPath $InstallRoot) -and (Get-ChildItem -LiteralPath $InstallRoot -Force | Select-Object -First 1)) {
    throw 'The target is not an empty Pandora Station installation directory. Your existing files were not changed.'
}
if (-not $DistroName) { $DistroName = 'PandoraStation-' + [Guid]::NewGuid().ToString('N').Substring(0,8) }
if ($DistroName -notmatch '^PandoraStation-[A-Za-z0-9-]+$') { throw 'Use a unique distro name beginning PandoraStation-.' }
if (-not $Repair -and -not $AcceptSoftwareInstall -and -not $PSBoundParameters.ContainsKey('WorkDiskGiB') -and -not $SkipWorkspace) {
    $diskAnswer = Read-Host 'Private VM work disk in GiB [32 recommended; Enter keeps 32]'
    if ($diskAnswer) {
        $parsedSize = 0
        if (-not [int]::TryParse($diskAnswer, [ref]$parsedSize) -or $parsedSize -lt 1 -or $parsedSize -gt 372) {
            throw 'Choose a whole number from 1 through 372 GiB.'
        }
        $WorkDiskGiB = $parsedSize
    }
}

Write-Host "`nPandora Station - local installation"
Write-Host "Location: $InstallRoot"
Write-Host "Private VM work disk: $WorkDiskGiB GiB (separate from the 400 GB application allowance)"
Write-Host 'Python and selected native runtimes are included. Other software is obtained directly from upstream.'
Write-Host ("Approved software download maximum: {0:N0} bytes (Python packages: {1:N0}; workspace files: {2:N0}; runtime software: {3:N0})." -f ($wheelDownloadBytes + $workspaceDownloadBytes + $runtimeDownloadBytes), $wheelDownloadBytes, $workspaceDownloadBytes, $runtimeDownloadBytes)
Write-Host 'Verified cached downloads are reused. Linux package setup requires additional internet downloads.'
Write-Host 'No model weights will be downloaded by this installer. Review sizes in Models > Setup.'
Write-Host 'Read README.md and LICENSES/THIRD-PARTY-NOTICES.txt before installing.'
if (-not $AcceptSoftwareInstall -and (Read-Host 'Continue and accept applicable third-party software terms? [y/N]') -notmatch '^(y|yes)$') { return }

# Refuse to update a running recipient app; never kill or modify another instance.
$running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($AppRoot + '\', [StringComparison]::OrdinalIgnoreCase) }
if ($running) { throw 'Close this Pandora Station installation before repair.' }
New-Item -ItemType Directory -Path $InstallRoot -Force | Out-Null
# Persist an installation marker before resumable work; no user settings are overwritten.
$receipt = @{product='PandoraStation'; version=1; install_root=$InstallRoot; distro=$DistroName; work_disk_gib=$WorkDiskGiB; status='installing'}
Write-InstallReceipt $receipt $markerPath
Copy-ReviewedTree (Join-Path $PacketRoot 'app') $AppRoot
# Keep scripts needed to repair the sandbox and prepare optional engines after model approval.
$InstalledScripts = Join-Path $AppRoot 'distribution\installer'
Copy-ReviewedTree $PSScriptRoot $InstalledScripts
$PythonRoot = Join-Path $InstallRoot 'python'
Assert-NoLinkedAncestor $PythonRoot
$Python = Join-Path $PythonRoot 'python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    # Reuse a registered compatible interpreter without modifying that Python
    # install. The application still gets its own isolated virtual environment.
    foreach ($registry in @('HKCU:\Software\Python\PythonCore\3.13\InstallPath', 'HKLM:\Software\Python\PythonCore\3.13\InstallPath')) {
        if (Test-Path -LiteralPath $registry) {
            $entry = Get-ItemProperty -LiteralPath $registry
            $candidate = $entry.ExecutablePath
            if (-not $candidate -and $entry.'(default)') { $candidate = Join-Path $entry.'(default)' 'python.exe' }
            if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                & $candidate -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3,13) and sys.maxsize > 2**32 else 1)'
                if ($LASTEXITCODE -eq 0) { $Python = $candidate; break }
            }
        }
    }
}
if (-not (Test-Path -LiteralPath $Python)) {
    $setup = Join-Path $PacketRoot 'payloads/python/python-3.13.17-amd64.exe'
    $arguments = "/quiet InstallAllUsers=0 TargetDir=`"$PythonRoot`" Include_launcher=0 InstallLauncherAllUsers=0 PrependPath=0 AssociateFiles=0 Shortcuts=0 Include_test=0 Include_doc=0"
    $process = Start-Process -FilePath $setup -ArgumentList $arguments -Wait -PassThru -WindowStyle Hidden
    if ($process.ExitCode -notin @(0,3010)) { throw "Python installation failed: $($process.ExitCode)" }
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Python setup did not create the requested interpreter. Install Python 3.13 x64, then choose Repair in Pandora.cmd; no existing Python was removed.' }
$receipt.python_executable = $Python
$EnvPython = Join-Path $AppRoot '.venv/Scripts/python.exe'
Assert-NoLinkedAncestor $EnvPython
if (-not (Test-Path -LiteralPath $EnvPython)) { Invoke-Checked $Python @('-m','venv',(Join-Path $AppRoot '.venv')) }
$DownloadPayloadRoot = Join-Path $InstallRoot 'download-cache/payloads'
Assert-NoLinkedAncestor $DownloadPayloadRoot
$WheelRoot = Join-Path $PacketRoot 'payloads/wheels'
if (-not $bundledWheels) {
    Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'acquire_software.py'),'--packet-root',$PacketRoot,'--cache-root',$DownloadPayloadRoot,'--group','wheels','--approved')
    $WheelRoot = Join-Path $DownloadPayloadRoot 'wheels'
}
Invoke-Checked $EnvPython @('-m','pip','--isolated','install','--disable-pip-version-check','--no-index','--find-links',$WheelRoot,'--require-hashes','-r',(Join-Path $PSScriptRoot 'requirements-core.lock'))
if ($runtimeDownloads.Count -gt 0) {
    Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'acquire_software.py'),'--packet-root',$PacketRoot,'--cache-root',$DownloadPayloadRoot,'--group','runtimes','--approved')
}
Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'install_runtimes.py'),'--app-root',$AppRoot,'--payload-root',(Join-Path $PacketRoot 'payloads'),'--download-root',$DownloadPayloadRoot)
Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'initialize_install.py'),'--app-root',$AppRoot,'--work-disk-gib',"$WorkDiskGiB")

$workspaceReady = $false
if (-not $SkipWorkspace) {
    $WorkspacePayloadRoot = Join-Path $PacketRoot 'payloads'
    if (-not $bundledWorkspace) {
        Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'acquire_software.py'),'--packet-root',$PacketRoot,'--cache-root',$DownloadPayloadRoot,'--group','workspace','--approved')
        $WorkspacePayloadRoot = $DownloadPayloadRoot
    }
    & (Join-Path $PSScriptRoot 'setup_workspace.ps1') -InstallRoot $AppRoot -DistroName $DistroName -WorkDiskGiB $WorkDiskGiB -PayloadRoot $WorkspacePayloadRoot -Resume:$Repair
    if (-not $?) { throw 'Sandbox setup did not finish. Follow its message, then choose Repair in Pandora.cmd.' }
    $workspaceReady = $true
}
Invoke-Checked $EnvPython @((Join-Path $PSScriptRoot 'check_install.py'),'--app-root',$AppRoot)
$receipt.status = if ($workspaceReady) {'installed'} else {'app_only'}
Write-InstallReceipt $receipt $markerPath
$launchPython = Join-Path $AppRoot '.venv/Scripts/pythonw.exe'
$launchArguments = '"' + (Join-Path $AppRoot 'main.py') + '"'
if (-not $NoShortcut) {
    $shell = New-Object -ComObject WScript.Shell
    $shortcutPath = Select-ShortcutPath ([Environment]::GetFolderPath('Desktop')) $launchPython $DistroName $shell
    $link = $shell.CreateShortcut($shortcutPath)
    $link.TargetPath = $launchPython
    $link.Arguments = $launchArguments
    $link.WorkingDirectory = $AppRoot
    $icon = Join-Path $AppRoot 'assets/pandora-diamond.ico'
    if (Test-Path -LiteralPath $icon) { $link.IconLocation = $icon }
    $link.Save()
}
Write-Host "`nInstalled. The red diamond tray controls remain available when Pandora Station is open."
Write-Host 'Open Models > Setup to review detected hardware, model sizes and approve downloads.'
if (-not $NoLaunch) {
    Start-Process -FilePath $launchPython -ArgumentList $launchArguments -WorkingDirectory $AppRoot -WindowStyle Hidden
}
