#For ResNet-50:
#export EDPOSE_COCO_PATH=/path/to/your/cocodir
python -m torch.distributed.launch --nproc_per_node=4  main_uvm_wireframe.py \
       --output_dir "output/uvm_v2_swinL_wireframe" \
       -c config/uvm_v2_wireframe_swinL.cfg.py \
       --options batch_size=1 epochs=36 lr_drop=33 gt_poly_len=2 start_epoch_dml=10 backbone='swin_L_384_22k' \
       --dataset_file "wireframe" \
       --coco_path "./data/wireframe"