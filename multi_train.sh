#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=6  main_uvm.py \
       --output_dir "output/uvm_v2_swinB" \
       -c config/uvm_v2.cfg.py \
       --options batch_size=4 epochs=24 lr_drop=22 gt_poly_len=40 start_epoch_dml=1 backbone='swin_B_384_22k' \
       --dataset_file="crowdai"