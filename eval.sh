#!/usr/bin/env bash
set -euo pipefail

dataset="${1:-crowdai}"
data_path="${2:-data/${dataset}}"
output_dir="${3:-output/${dataset}_eval}"

case "${dataset}" in
  crowdai)
    entrypoint=main_uvm.py
    config=config/uvm_v2.cfg.py
    checkpoint=weights/crowdai_r50.pth
    ;;
  challenge)
    entrypoint=main_uvm_challenge.py
    config=config/uvm_v2_challenge.cfg.py
    checkpoint=weights/challenge_r50.pth
    ;;
  multi_vector)
    entrypoint=main_uvm_multi_vector.py
    config=config/uvm_v2_multi_vector.cfg.py
    checkpoint=weights/multi_vector_r50.pth
    ;;
  scenecad)
    entrypoint=main_uvm_scenecad.py
    config=config/uvm_v2_scenecad.cfg.py
    checkpoint=weights/scenecad_r50.pth
    ;;
  stru3d)
    entrypoint=main_uvm_stru3d.py
    config=config/uvm_v2_stru3d.cfg.py
    checkpoint=weights/stru3d_r50.pth
    ;;
  topo_boundary)
    entrypoint=main_uvm_topo_boundary.py
    config=config/uvm_v2_topo_boundary.cfg.py
    checkpoint=weights/topo_boundary_r50.pth
    ;;
  wireframe)
    entrypoint=main_uvm_wireframe.py
    config=config/uvm_v2_wireframe.cfg.py
    checkpoint=weights/wireframe_r50.pth
    ;;
  *)
    echo "Unknown dataset: ${dataset}" >&2
    echo "Supported: crowdai, challenge, multi_vector, scenecad, stru3d, topo_boundary, wireframe" >&2
    exit 2
    ;;
esac

python "${entrypoint}" \
  -c "${config}" \
  --dataset_file "${dataset}" \
  --coco_path "${data_path}" \
  --resume "${checkpoint}" \
  --output_dir "${output_dir}" \
  --eval
