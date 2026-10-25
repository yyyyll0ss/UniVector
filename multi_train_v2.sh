#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=6  main_uvm.py \
       --output_dir "output/uvm_v2_r50" \
       -c config/uvm_v2.cfg.py \
       --options batch_size=7 epochs=60 lr_drop=55 gt_poly_len=40 backbone='resnet50' \
       --dataset_file="crowdai"