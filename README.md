# UniVector

UniVector is a transformer-based vector primitive detector derived from ED-Pose. This release contains the source code, task configurations, weight manifests, and reproducible environment specifications. Trained weights and the ResNet-50 pretraining checkpoint are distributed separately and are not stored in the Git repository.

The original private datasets, experiment logs, caches, and platform-specific build products are intentionally not included. See `README_EDPOSE.md` for the upstream ED-Pose documentation and `LICENSE` for licensing terms.

## Contents

```text
UniVector/
├── config/                 task and model configurations
├── datasets/               dataset loaders and transforms
├── models/                 UniVector/ED-Pose models and CUDA operator sources
├── evaluate/               evaluation source code
├── diff_ras/               differentiable rasterizer source
├── boundary_iou/           boundary-IoU extension source
├── detectron2/             vendored Detectron2 components
├── util/                   training utilities
├── weights/                downloaded task checkpoints (not tracked by Git)
├── pretrain/               downloaded DINO initialization (not tracked by Git)
├── environment.yml         tested legacy environment specification
├── requirements.txt        Python dependencies
└── WEIGHTS.md              weight provenance and checksums
```

## Installation

The original ED-Pose documentation reports Python 3.7.3, PyTorch 1.9.0, and
CUDA 11.1. UniVector uses the resolvable compatibility stack Python 3.9,
PyTorch 1.12.0, torchvision 0.13.0, and CUDA 11.3. The environment is supplied
in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate univector
bash scripts/build_extensions.sh
```

The Conda environment provides the CUDA runtime, but extension compilation also
requires a system CUDA 11.3 toolkit (`nvcc`) and a matching `CUDA_HOME`. More
environment details are recorded in `ENVIRONMENT.md`.

## Data

Datasets are not redistributed. Place each dataset below `data/` and pass the location with `--coco_path`:

The project dataset is currently available from
[Baidu Netdisk](https://pan.baidu.com/s/1h3gWhgFULu4AMTs4rWO9WQ) with extraction
code `93qh`.

```text
data/<dataset>/
├── annotations/
├── train/
└── val/
```

The exact image and annotation conventions are implemented by the corresponding loader in `datasets/`. Supported dataset identifiers are `crowdai`, `challenge`, `multi_vector`, `scenecad`, `stru3d`, `topo_boundary`, and `wireframe`.

## Weights

Model binaries are hosted outside GitHub. After downloading them, place the
files at the paths listed in `WEIGHTS.md`, then verify them with:

```bash
sha256sum -c checksums.sha256
```

The legacy topological-boundary metric also accepts `UNIVECTOR_DATA_ROOT` when datasets are stored outside the repository.

## Evaluation

Run evaluation through the unified wrapper. The optional second and third
arguments override the dataset and output paths:

```bash
bash eval.sh multi_vector data/multi_vector output/multi_vector_eval
```

Use the matching entry point, configuration, and checkpoint for other tasks:

| Task | Entry point | Configuration | Checkpoint |
|---|---|---|---|
| CrowdAI | `main_uvm.py` | `config/uvm_v2.cfg.py` | `weights/crowdai_r50.pth` |
| Challenge | `main_uvm_challenge.py` | `config/uvm_v2_challenge.cfg.py` | `weights/challenge_r50.pth` |
| Multi-vector | `main_uvm_multi_vector.py` | `config/uvm_v2_multi_vector.cfg.py` | `weights/multi_vector_r50.pth` |
| SceneCAD | `main_uvm_scenecad.py` | `config/uvm_v2_scenecad.cfg.py` | `weights/scenecad_r50.pth` |
| Structured3D | `main_uvm_stru3d.py` | `config/uvm_v2_stru3d.cfg.py` | `weights/stru3d_r50.pth` |
| Topological boundary | `main_uvm_topo_boundary.py` | `config/uvm_v2_topo_boundary.cfg.py` | `weights/topo_boundary_r50.pth` |
| Wireframe | `main_uvm_wireframe.py` | `config/uvm_v2_wireframe.cfg.py` | `weights/wireframe_r50.pth` |

For distributed training, replace `python` with the launcher appropriate to the installed PyTorch version and provide the desired training options. The legacy commands used by the original experiments remain in `multi_train*.sh`.

## Release notes

- All local absolute paths in the copied source were converted to repository-relative paths.
- Hard-coded GPU visibility settings were removed; use `CUDA_VISIBLE_DEVICES` externally.
- Default resume/pretraining paths that referred to unavailable experiments were cleared.
- Generated binaries and caches were excluded. Extensions are rebuilt from source.
- `weights/scenecad_r50.pth` is a full training checkpoint because no separate best-model checkpoint was present.

## Acknowledgements and license

This project builds on ED-Pose, DINO, Deformable DETR, Detectron2, and related evaluation projects. Retain the notices in `LICENSE` when redistributing the software or checkpoints.
