#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=4  main_uvm_challenge.py \
       --output_dir "output/uvm_v2_r50_challenge" \
       -c config/uvm_v2_challenge.cfg.py \
       --options batch_size=3 epochs=100 lr_drop=90 gt_poly_len=30 start_epoch_dml=10 backbone='resnet50' \
       --dataset_file="challenge" \
       --coco_path "./data/challenge"