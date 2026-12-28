# Qwen4 vision on GTX 16

This Windows reader targets GTX 16 cards with compute capability 7.5. It runs the same F16 visual projector at the selected image detail. On these cards Strata’s mixed-precision matrix products can be slow. The patch widens the already rounded inputs to FP32, uses cuBLAS SGEMM for projections and attention, and preserves the F16 score and probability boundaries. Different accumulation orders can produce small floating-point differences.

## Local build

From the project root, run `python native/strata_gtx_vision/build.py`. The build uses Visual Studio 2022 x64, CUDA 12.9 under `user_data/runtime/dory2/cuda129` and the local Git objects for Strata v0.2.26 at commit `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`. No source checkout changes or network access are needed. The build writes to `tmp/build_strata_gtx_vision`. The upstream licenses are included here.

## Selection

Pandora checks for `gtx-reader-v1/strata-vision-gtx.exe` beside the versioned Strata directory. Only an executable matching the reviewed SHA-256 in `pandora/strata_vision.py` can be selected. The directory must contain just that file. Local rebuilds may differ, so the build never installs itself or updates the pin. The existing Strata install supplies cuBLAS.

The optimized path applies to Qwen4 on GTX 16 at up to 1,024 image tokens. Other cards, larger budgets and installations without this verified reader use the standard reader. No change to the model, input pixels, action schema or number of image tokens is required.
