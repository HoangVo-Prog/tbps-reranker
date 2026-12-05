#!/bin/bash
DATASET_NAME="RSTPReid"

CUDA_VISIBLE_DEVICES=0 \
python train.py \
--name irra \
--img_aug \
--batch_size 64 \
--dataset_name $DATASET_NAME \
--loss_names 'itc' \
--num_epoch 60 \
--root_dir ./data

# --lr-total-epochs 60
# --eval-after-epoch 0