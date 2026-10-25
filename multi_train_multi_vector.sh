#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --master_port 11111 --nproc_per_node=4  main_uvm_multi_vector.py \
       --output_dir "output/uvm_v2_r50_multi_vector" \
       -c config/uvm_v2_multi_vector.cfg.py \
       --options batch_size=6 epochs=30 lr_drop=27 gt_poly_len=40 start_epoch_dml=5 backbone='resnet50' dropout=0.0 \
       --dataset_file="multi_vector" \
       --coco_path "./data/multi_vector"
