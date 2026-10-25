#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python -m pip install -v "$repo_dir/models/edpose/ops"
python -m pip install -v "$repo_dir/diff_ras"
python -m pip install -v "$repo_dir/boundary_iou"
