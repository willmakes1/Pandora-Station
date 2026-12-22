[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$InstallRoot,
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_-]{0,63}$')][string]$DistroName = '',
    [ValidateRange(1,372)][int]$WorkDiskGiB = 32,
    [string]$PayloadRoot = '',
    [switch]$Resume,
    [switch]$ProjectRuntimes,
    [switch]$ProjectEditor
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Write-SetupProgress([string]$Message) {
    # Write directly to the redirected stdout consumed by Pandora's worker.
    # Write-Host/Out-Host use PowerShell's host stream and can disappear there.
    [Console]::Out.WriteLine('Workspace setup: ' + $Message)
    [Console]::Out.Flush()
}
function Get-WorkspaceSha256([string]$LiteralPath) {
    # Use the framework API even when the inherited module path hides Get-FileHash.
    $stream = [IO.File]::OpenRead($LiteralPath)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $algorithm.Dispose(); $stream.Dispose() }
}
$root = [IO.Path]::GetFullPath($InstallRoot)
Write-SetupProgress 'Checking WSL2 and the application environment.'
if (!(Test-Path -LiteralPath (Join-Path $root 'pandora/mini_task_executor.py'))) { throw 'InstallRoot must contain the clean Pandora application.' }
$wsl = Join-Path $env:SystemRoot 'System32/wsl.exe'
if (!(Test-Path -LiteralPath $wsl)) { throw 'Install WSL2 first: open Administrator PowerShell, run wsl --install --no-distribution, reboot, then rerun Install.' }
& $wsl --status | ForEach-Object { [Console]::Out.WriteLine([string]$_) }
[Console]::Out.Flush()
if ($LASTEXITCODE -ne 0) { throw 'WSL2 is not ready. Run wsl --install --no-distribution from Administrator PowerShell, reboot, then rerun Install.' }
$python = Join-Path $root '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Install the Pandora Python environment before the workspace.' }
$pathsJson = & $python -B (Join-Path $PSScriptRoot 'profile_paths.py') --app-root $root
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the selected agent profile. No workspace was changed.' }
$profilePaths = ($pathsJson | Out-String | ConvertFrom-Json)
Write-SetupProgress 'Checking the selected agent and workspace ownership.'
$dataRoot = [IO.Path]::GetFullPath([string]$profilePaths.data_root)
$sharedRoot = [IO.Path]::GetFullPath([string]$profilePaths.shared_root)
$receiptDir = Join-Path $dataRoot 'install'
New-Item -ItemType Directory -Force -Path $receiptDir | Out-Null
$receiptPath = Join-Path $receiptDir 'workspace.json'
$configDir = Join-Path $dataRoot 'local_vm'
$configPath = Join-Path $configDir 'config.json'
$receipt = $null
$previousConfig = $null
if (Test-Path -LiteralPath $receiptPath) {
    $receipt = Get-Content -LiteralPath $receiptPath -Encoding UTF8 -Raw | ConvertFrom-Json
    if (!$Resume) { throw 'A workspace installation already exists. Use Repair / Resume to continue it; no existing VM was changed.' }
    if ($receipt.install_root -ne $root) { throw 'Workspace receipt belongs to another installation.' }
    if ($receipt.PSObject.Properties.Name -contains 'profile_id') {
        if ($receipt.profile_id -ne $profilePaths.profile_id) { throw 'Workspace receipt belongs to another agent profile.' }
    } elseif ($profilePaths.profile_id -ne 'legacy') {
        throw 'Unbound workspace receipt cannot be adopted by a new agent profile.'
    }
    if ($DistroName -and $DistroName -ne $receipt.distro) { throw 'Cannot change distro identity during resume.' }
    $storedDiskGiB = 0
    if (-not [int]::TryParse([string]$receipt.work_disk_gib, [ref]$storedDiskGiB) -or $storedDiskGiB -lt 1 -or $storedDiskGiB -gt 372) {
        throw 'Workspace receipt has an invalid work disk size.'
    }
    if ($PSBoundParameters.ContainsKey('WorkDiskGiB') -and $WorkDiskGiB -ne $storedDiskGiB) { throw 'Cannot resize an existing work disk during repair.' }
    $WorkDiskGiB = $storedDiskGiB
    $DistroName = $receipt.distro
    if (Test-Path -LiteralPath $configPath) {
        $previousConfig = Get-Content -LiteralPath $configPath -Encoding UTF8 -Raw | ConvertFrom-Json
        if ($previousConfig.backend -ne 'wsl2' -or $previousConfig.location -ne 'this_pc' -or $previousConfig.distro -ne $DistroName) {
            throw 'Existing workspace configuration does not match the installation receipt. Repair did not replace it.'
        }
        $sessionGuid = [Guid]::Empty
        if (-not [Guid]::TryParse([string]$previousConfig.task_session_id, [ref]$sessionGuid)) {
            throw 'Existing workspace session identifier is invalid. Repair did not replace it.'
        }
    }
} else {
    if (Test-Path -LiteralPath $configPath) { throw 'Existing local VM config found without an installer receipt. Refusing to replace it.' }
    if (!$DistroName) { $DistroName = 'PandoraWorkspace-' + [Guid]::NewGuid().ToString('N').Substring(0,8) }
}
# Assignment from a repair receipt does not rerun parameter validation. Keep
# the name a single unquoted token for WSL's native command-line parser.
if ($DistroName -notmatch '^[A-Za-z][A-Za-z0-9_-]{0,63}$') { throw 'Workspace receipt has an invalid distro name.' }
$ownerArgs = @((Join-Path $PSScriptRoot 'profile_paths.py'), '--app-root', $root, '--profile-id', $profilePaths.profile_id, '--verify-wsl-owner', $DistroName)
& $python -B @ownerArgs
if ($LASTEXITCODE -ne 0) { throw 'Workspace ownership could not be confirmed. No VM was modified.' }
$existing = @(& $wsl --list --quiet) | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ }
if ($LASTEXITCODE -ne 0) { throw 'Could not enumerate WSL distributions.' }
if (($existing -contains $DistroName) -and !$receipt) { throw "Distro $DistroName already exists and is not owned by this installation." }
$cache = Join-Path $sharedRoot 'install/payloads'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
$rootfsName = 'ubuntu-24.04.5-wsl-amd64.wsl'
$rootfsHash = 'bb415d824822c4b878125729af451a5d18fb13d1cf5cbed9a7393ad64ac6039e'
$rootfs = Join-Path $cache $rootfsName
if ($PayloadRoot -and (Test-Path -LiteralPath (Join-Path $PayloadRoot $rootfsName))) {
    $rootfs = [IO.Path]::GetFullPath((Join-Path $PayloadRoot $rootfsName))
} elseif ($PayloadRoot -and (Test-Path -LiteralPath (Join-Path $PayloadRoot "workspace/$rootfsName"))) {
    $rootfs = [IO.Path]::GetFullPath((Join-Path $PayloadRoot "workspace/$rootfsName"))
}
if (!($existing -contains $DistroName)) {
    if (!(Test-Path -LiteralPath $rootfs)) {
        Write-SetupProgress 'Downloading the official Ubuntu workspace (software only; no AI models).'
        $partial = "$rootfs.partial"
        $savedDownloadProgress = $ProgressPreference
        try {
            # WinPS5 redraws its progress UI very frequently during large downloads.
            # Pandora reports elapsed status while this individual request runs.
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -UseBasicParsing -Uri "https://releases.ubuntu.com/noble/$rootfsName" -OutFile $partial
        } finally { $ProgressPreference = $savedDownloadProgress }
        Write-SetupProgress 'Download finished; verifying the Ubuntu image checksum.'
        if ((Get-WorkspaceSha256 $partial) -ne $rootfsHash) { throw 'Ubuntu image checksum mismatch. Installation stopped.' }
        Move-Item -LiteralPath $partial -Destination $rootfs
    }
    Write-SetupProgress 'Verifying the cached Ubuntu image.'
    if ((Get-WorkspaceSha256 $rootfs) -ne $rootfsHash) { throw 'Cached Ubuntu image checksum mismatch.' }
    $location = Join-Path $dataRoot 'workspace_vm'
    if (Test-Path -LiteralPath $location) {
        $directory = Get-Item -LiteralPath $location -Force
        # WSL can fail before creating its VHD. Resume only our own empty
        # import directory; never adopt or delete a partially imported disk.
        $ownedEmptyImport = $Resume -and $receipt -and $receipt.state -eq 'importing' -and
            $directory.PSIsContainer -and !($directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
            @(Get-ChildItem -LiteralPath $location -Force).Count -eq 0
        if (!$ownedEmptyImport) { throw 'Workspace VM directory already exists. Inspect the failed import before continuing; it is not deleted automatically.' }
    } else {
        New-Item -ItemType Directory -Path $location | Out-Null
    }
    if (!$receipt) {
        $receipt = [ordered]@{version=2;install_root=$root;profile_id=$profilePaths.profile_id;distro=$DistroName;work_disk_gib=$WorkDiskGiB;instance_id=[Guid]::NewGuid().ToString();state='importing';rootfs_sha256=$rootfsHash}
    }
    [IO.File]::WriteAllText($receiptPath, ($receipt | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
    Write-SetupProgress 'Importing the separate WSL2 workspace; this can take several minutes.'
    & $wsl --import $DistroName $location $rootfs --version 2
    if ($LASTEXITCODE -ne 0) { throw 'WSL import failed. The private VM directory was retained for diagnosis.' }
}
function Invoke-Guest([string[]]$Arguments) {
    & $wsl -d $DistroName -u root --exec @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Workspace setup step failed (exit $LASTEXITCODE). Use Repair to resume; no other distro was stopped." }
}
# An idle WSL distro may stop while Windows builds the bundle. Ubuntu cleans
# /tmp on its next start, so all installer stages must use persistent storage.
Write-SetupProgress 'Preparing the workspace software bundle.'
Invoke-Guest @('/usr/bin/install','-d','-m','0700','/var/lib/pandora-install/source')
# Binary pipe, not a PowerShell text pipe: also works on repair with Windows
# drive mounts and process interop disabled inside the new distro.
$python = Join-Path $root '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Install the Pandora Python environment before the workspace.' }
$bundle = Join-Path $receiptDir 'workspace-input.tar.gz'
$bundleArgs = @((Join-Path $PSScriptRoot 'workspace/build_bundle.py'), '--app', $root, '--installer', $PSScriptRoot, '--output', $bundle)
if ($PayloadRoot) { $bundleArgs += @('--payloads', $PayloadRoot) }
& $python -B @bundleArgs
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the clean workspace source bundle.' }
$psi = [Diagnostics.ProcessStartInfo]::new()
$psi.FileName = $wsl
$psi.Arguments = '-d ' + $DistroName + ' -u root --exec /bin/tar -xz -C /var/lib/pandora-install/source'
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardInput = $true
Write-SetupProgress 'Transferring the application tools into the workspace.'
$proc = [Diagnostics.Process]::Start($psi)
$inputFile = [IO.File]::OpenRead($bundle)
try { $inputFile.CopyTo($proc.StandardInput.BaseStream) } finally { $inputFile.Dispose(); $proc.StandardInput.Close() }
$proc.WaitForExit()
if ($proc.ExitCode -ne 0) { throw 'Workspace source transfer failed.' }
Write-SetupProgress 'Installing Blender, CAD, document and workspace dependencies.'
$projectComponents = ''
if ($ProjectRuntimes) { $projectComponents = 'all' }
if ($ProjectEditor) { $projectComponents = 'all,editor' }
Invoke-Guest @('/bin/bash','/var/lib/pandora-install/source/workspace/provision.sh',([string]$WorkDiskGiB),([string]$receipt.instance_id),'wsl2',$projectComponents)
# Terminate only the newly installed distro so its no-interop/no-host-mount
# settings take effect before validating the actual executor.
Write-SetupProgress 'Applying isolation settings to the newly installed workspace.'
& $wsl --terminate $DistroName
if ($LASTEXITCODE -ne 0) { throw 'Could not restart the newly installed workspace.' }
Write-SetupProgress 'Verifying workspace tools and isolation.'
Invoke-Guest @('/bin/sh','/opt/mini-harley/local_workspace_entry.sh','--install-check')
$verified = & $wsl -d $DistroName -u root --exec /usr/bin/cat /var/lib/pandora-install/checks/verification.json
if ($LASTEXITCODE -ne 0) { throw 'Workspace verification receipt unavailable.' }
$checks = ($verified | Out-String | ConvertFrom-Json)
if ($checks.passed -ne $true) { throw 'Workspace smoke checks did not pass; executor remains disabled in the app.' }
# Return the freshly reconstructed source through a binary pipe. Preserve an
# existing editable source on repair; do not overwrite recipient customization.
$avatarSource = Join-Path $root 'assets/avatar/harley/harley.blend'
if (!(Test-Path -LiteralPath $avatarSource) -and (Test-Path -LiteralPath (Join-Path $root 'assets/avatar/harley/harley.glb'))) {
    Write-SetupProgress 'Saving the editable avatar source.'
    $exportInfo = [Diagnostics.ProcessStartInfo]::new()
    $exportInfo.FileName = $wsl
    $exportInfo.Arguments = '-d ' + $DistroName + ' -u root --exec /usr/bin/cat /var/lib/pandora-install/harley.blend'
    $exportInfo.UseShellExecute = $false
    $exportInfo.CreateNoWindow = $true
    $exportInfo.RedirectStandardOutput = $true
    $export = [Diagnostics.Process]::Start($exportInfo)
    $avatarTemporary = "$avatarSource.partial"
    $destination = [IO.File]::Create($avatarTemporary)
    try { $export.StandardOutput.BaseStream.CopyTo($destination) } finally { $destination.Dispose() }
    $export.WaitForExit()
    if ($export.ExitCode -ne 0 -or (Get-Item -LiteralPath $avatarTemporary).Length -lt 12) { throw 'Editable avatar source transfer failed; repair can retry it.' }
    Move-Item -LiteralPath $avatarTemporary -Destination $avatarSource
}
Write-SetupProgress 'Saving verified workspace settings.'
New-Item -ItemType Directory -Force -Path $configDir | Out-Null
$config = [ordered]@{}
if ($previousConfig) {
    foreach ($property in $previousConfig.PSObject.Properties) { $config[$property.Name] = $property.Value }
} else {
    $config['task_session_id'] = [Guid]::NewGuid().ToString()
}
# Repaired transport/capability fields may change; the existing workspace
# session and unrelated operator settings must survive so saved work stays visible.
$config['backend'] = 'wsl2'
$config['location'] = 'this_pc'
$config['distro'] = $DistroName
$config['executor_available'] = $true
$config['collaboration_enabled'] = $false
$config['remote_argv'] = @($wsl,'-d',$DistroName,'-u','root','--exec','/bin/sh','/opt/mini-harley/local_workspace_entry.sh')
[IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($false))
$receipt.state='verified'
[IO.File]::WriteAllText($receiptPath, ($receipt | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($false))
& $python -B @ownerArgs --record-ready $receipt.instance_id
if ($LASTEXITCODE -ne 0) { throw 'Workspace verification passed, but profile registration failed. Choose Repair to retry.' }
Write-SetupProgress "Local workspace ready ($WorkDiskGiB GiB artifact disk). No AI model was downloaded."
