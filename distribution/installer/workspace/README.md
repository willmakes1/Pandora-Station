# Local workspace installation

`setup_workspace.ps1 -InstallRoot <installed app> -PayloadRoot <packet payloads> -WorkDiskGiB 6`
creates a uniquely named, local WSL2 distribution. It never exports the owner's VM,
uses SSH, changes global `.wslconfig`, shuts down WSL globally, or modifies another
distribution. The app's host `local_vm/config.json` is enabled only after the fixed
Python boundary, Blender save and CadQuery export checks pass. Orca's actual CLI
loader is checked during provisioning. These checks are not a physical-print test.

Windows must already have working WSL2. If missing, the installer gives the exact
administrator command `wsl --install --no-distribution` and asks the user to reboot
and rerun. Virtualization must be enabled in firmware. No administrator password
or SSH keys are requested or included. Resume uses the same installer receipt and
never adopts an unrelated distribution. The work-disk capacity cannot change on
repair; resizing is a separate operation.

The work/artifact disk at `/var/lib/pandora-data.ext4` is sparse with a logical
capacity chosen at install time (default 32 GiB). This is separate from the WSL root
disk and the app's400 GB storage accounting. Sparse storage still needs free host
disk space as data grows. The installer leaves distribution data intact on failure.

An official clean Ubuntu image and Orca release/source archives can be bundled in
`payloads/workspace`. Hashes are pinned in the scripts. Software acquisition uses
Ubuntu signed package metadata and PyPI wheels; no model weights are acquired by
workspace setup. Initial provisioning requires Internet access for Ubuntu package
dependencies and CadQuery wheels. This is not an entirely offline OS installer.
The exact installed Ubuntu packages and CadQuery dependency report are recorded
under `/var/lib/pandora-install/`. Python wheel dependencies are resolved by pip
and therefore are not a reproducible transitive lock; the top-level CadQuery
version is pinned and its report records the chosen wheel hashes.

Ubuntu's packaged AppArmor/bubblewrap profiles are used when applicable. If the
kernel or local security policy prevents creating the sandbox, the smoke check
fails and the app's executor stays disabled. Setup never globally disables
AppArmor/user-namespace restrictions or changes another distribution to bypass it.

Installed software:

- Ubuntu24.04.5 x86-64 WSL image, SHA256
  `bb415d824822c4b878125729af451a5d18fb13d1cf5cbed9a7393ad64ac6039e`.
- Ubuntu Blender4.0.2 (`4.0.2+dfsg-1ubuntu8`), including distribution copyright notices.
- CadQuery2.8.0 in a root-owned separate Python environment.
- OrcaSlicer2.5.3 AppImage and its matching source/profile archive; source is retained.
- Bubblewrap, libseccomp, Python scientific libraries and runtime libraries.

After provisioning, Windows drive automount and Windows executable interop are
disabled for this distro. Agent-generated code runs as an unprivileged user inside
the existing bubblewrap/seccomp boundary, without network or host-drive access.
The root-owned transport mounts the work disk then drops privileges. WSL still
shares Microsoft's virtualization platform/kernel; this is not a claim of perfect
isolation against OS vulnerabilities. Repair transfers a checked source bundle
through binary stdin and does not re-enable host mounts.

The editable `harley.blend` is reconstructed from the packet's public GLB using
the recipient's installed Blender version. The rig and animation actions are
checked after save/reopen, resources are packed, and the source is returned to
the installed avatar folder. This avoids transferring the owner's historical
Blender source or publishing a file incompatible with the included Blender
version. Existing recipient `.blend` files are preserved on repair. It restores
the exported mesh/rig/animations, not the creator's original modifier history.

Sources checked on2026-12-05:

- https://learn.microsoft.com/en-us/windows/wsl/use-custom-distro
- https://learn.microsoft.com/en-us/windows/wsl/install
- https://releases.ubuntu.com/noble/SHA256SUMS
- https://packages.ubuntu.com/noble/blender
- https://pypi.org/project/cadquery/2.8.0/
- https://github.com/OrcaSlicer/OrcaSlicer/releases/tag/v2.5.3

The installer was syntax/contract checked without starting an owner's VM. A clean
Windows/WSL installation remains the required environment-specific acceptance
test; no claim is made that such a full install was run during packet assembly.
