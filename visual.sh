EXP_DIR=output/crowdai_visual
python visual.py \
       --output_dir ${EXP_DIR} \
       --resume weights/crowdai_r50.pth \
       --eval
