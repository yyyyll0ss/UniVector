#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=2  main_uvm_scenecad.py \
       --output_dir "output/uvm_v2_r50_scenecad" \
       -c config/uvm_v2_scenecad.cfg.py \
       --options batch_size=18 epochs=400 lr_drop=320 gt_poly_len=40 num_group=20 backbone='resnet50' \
       --dataset_file "scenecad" \
       --coco_path "./data/scenecad"
