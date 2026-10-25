#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=4  main_uvm_stru3d.py \
       --output_dir "output/uvm_v2_r50_stru3d" \
       -c config/uvm_v2_stru3d.cfg.py \
       --options batch_size=12 epochs=150 lr_drop=130 gt_poly_len=40 num_group=20 backbone='resnet50' \
       --dataset_file "stru3d" \
       --coco_path "./data/stru3d"