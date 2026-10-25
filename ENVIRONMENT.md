# Environment information

## Reproducibility target

The release environment uses:

- Python 3.9
- PyTorch 1.12.0
- torchvision 0.13.0
- CUDA runtime 11.3
- NumPy 1.23.5
- SciPy 1.9.3

The upstream ED-Pose documentation reports Python 3.7.3, PyTorch 1.9.0, and
CUDA 11.1, but that environment can no longer be resolved from the configured
channels. In addition, `fairscale==0.4.13` and `multiprocess==0.70.15` require a
newer Python, FairScale requires NumPy 1.22 or newer, and SciPy 1.7.3 requires
NumPy older than 1.23. The versions above form a resolvable combination and
match the PyTorch 1.12/torchvision 0.13 API pair used for release smoke tests.

Exact historical package metadata was not present in the source tree, so the
remaining pins are a compatibility specification rather than an export of the
original training environment.

The release smoke tests were run with Python 3.9.18, PyTorch 1.12.0+cu113,
and torchvision 0.13.0. Model construction, strict checkpoint loading, data
loading, forward inference, and post-processing passed for all seven released
tasks. The validation host had no usable GPU, so native CUDA execution and
performance were not measured there.

## Native extensions

The repository includes source for three native components:

- `models/edpose/ops`: multi-scale deformable attention
- `diff_ras`: differentiable rasterizer
- `boundary_iou`: boundary-IoU extension

Build all three with `bash scripts/build_extensions.sh` after activating the environment.

The Conda `cudatoolkit` package supplies runtime libraries but not `nvcc`.
Building the two CUDA extensions therefore also requires a system CUDA 11.3
toolkit with `CUDA_HOME` set correctly. GCC 9 or 10 is recommended for CUDA
11.3. A GPU does not need to be visible while compiling the extensions.

## Packaging-host snapshot

The release was assembled on 2026-10-23 with:

- Linux 5.8.0-43-generic, x86_64
- GCC 9.4.0
- System `nvcc` 10.1
- Active shell Python 3.9.18
- Active shell PyTorch 2.4.1+cu121 and torchvision 0.19.1+cu121

This host snapshot is informational only. It differs from the historical training stack and was not used as the release compatibility target.
