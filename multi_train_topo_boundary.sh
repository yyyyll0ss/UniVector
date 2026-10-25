#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=6  main_uvm_topo_boundary.py \
       --output_dir "output/uvm_v2_r50_topo_boundary" \
       -c config/uvm_v2_topo_boundary.cfg.py \
       --options batch_size=4 epochs=60 lr_drop=55 gt_poly_len=40 start_epoch_dml=10 backbone='resnet50' \
       --dataset_file "topo_boundary" \
       --coco_path "./data/topo_boundary"