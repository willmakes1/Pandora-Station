# Qwen4 acceleration core

Optional local CUDA acceleration for **Qwen4 IQ4_XS**, built against [Strata v0.2.34](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22). The current integration supports **Windows x64 / CUDA sm86**, with a locally prepared DFlash2 drafter. Standard Strata and Dory runtimes remain separate.

## Enable

1. Prepare the target, vision projector, standard Strata runtime and [DFlash2 files](../../docs/QWEN4_STRATA_ACCELERATION.md).
2. Install a reviewed compatible acceleration core using the steps below.
3. In **Agent Config → Advanced → Runtime and cache**, enable **Qwen acceleration (experimental)** and save. Restart the worker or start a fresh trial using **Use app settings**.

If optional acceleration artifacts are absent, Pandora uses standard Strata. Installed artifacts with changed bytes fail verification. The runtime checks device and model eligibility; compiling for another GPU architecture does not remove these guards or establish support. This core has no supported macOS or Linux integration.

**Coordinated prefetch (experimental)** is a separate, default-off child control for bounded CPU expert warming and eligible greedy verifier scheduling. Leave it off for the basic acceleration path. Neither control changes target weights, expert selection, context capacity or sampling settings. Speed depends on hardware and workload; no throughput is guaranteed.

## Build locally

Requirements: **Visual Studio 2022 x64 C++ tools**, **CUDA 12.9**, **CMake**, **Ninja**, and a clean Strata checkout with submodules initialized at commit `eb6613fa60b2cf8ce565bd240950988ff67baf22`.

Apply the included [current patch](strata-v0.2.34-v3.patch) once. Its V3 filename is a build identifier, not an additional GUI mode. From the Pandora repository root in PowerShell, substitute your source and toolkit paths:

```powershell
$strataSource = 'C:\src\Strata'
$strataPatch = (Resolve-Path .\native\strata_lanes\strata-v0.2.34-v3.patch).Path
git -C $strataSource rev-parse HEAD
git -C $strataSource apply --check $strataPatch
git -C $strataSource apply $strataPatch
.\scripts\build_strata_lanes.ps1 -SourceDir $strataSource -CudaRoot 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9' -Check
```

Confirm `rev-parse` reports the pinned commit before applying. The [build script](../../scripts/build_strata_lanes.ps1) builds the main engine with `q4_lite` geometry into `tmp/lanes-build/main`; it does not install or launch it. `-Check` runs CPU checks. Optional `-SamplingDevice GPU-...` runs synthetic CUDA sampling and kernel checks on the specified device; do not run GPU checks alongside active inference.

## Install a reviewed artifact

With the standard DFlash2 component prepared, use Pandora's Python environment:

```powershell
python scripts/prepare_strata_lanes.py tmp/lanes-build/main/strata.exe --version 3
```

The [installer](../../scripts/prepare_strata_lanes.py) accepts only the exact reviewed size and SHA-256 recorded in [the V3 artifact pin](../../assets/runtime/qwen4-lanes-v3-sm86.json). It never trusts a hash supplied by an imported executable, downloads models, or edits your profile. An independently compiled binary can differ because of its toolchain. A mismatch needs separate maintainer review and an updated trusted pin; it is not automatically approved. Existing installations are not overwritten.

## Included implementation

The patch includes target-validated speculative execution, grouped expert operations, GPU sampling and verifier scheduling changes. Eligible paths reduce host synchronization and reuse resident expert work; unsupported shapes and placements retain their existing paths. The target model remains authoritative for token acceptance.

Synthetic checks cover sampling, block verification and routing/publication behavior. They test implementation properties rather than language quality or end-to-end performance. The patch and build scripts are source inputs; model weights and a CUDA toolkit are separate dependencies.

[Strata license](LICENSE-Strata.txt) · [strata-relic attribution](NOTICE.txt) · [strata-relic license](LICENSE-strata-relic.txt)
