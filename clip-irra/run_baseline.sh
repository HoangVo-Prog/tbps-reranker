#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
DATASET_NAME="${DATASET_NAME:-RSTPReid}"
DATA_ROOT="${DATA_ROOT:-./data}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python train.py \
    --name clip-irra \
    --img_aug \
    --batch_size 64 \
    --dataset_name "$DATASET_NAME" \
    --loss_names itc \
    --num_epoch 60 \
    --root_dir "$DATA_ROOT" \
    "$@"
