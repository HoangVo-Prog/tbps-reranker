#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${BACKBONE_CHECKPOINT:?Set BACKBONE_CHECKPOINT to a CLIP+ITC checkpoint}"
DATASET_NAME=${DATASET_NAME:-RSTPReid}
COMPONENTS=${COMPONENTS:-A}
FREEZE_BACKBONE=${FREEZE_BACKBONE:-true}
if [[ "$FREEZE_BACKBONE" == true ]]; then
    freeze=(--freeze_backbone)
    TRAIN_MODE=${TRAIN_MODE:-full}
    ITC_LOSS_WEIGHT=${ITC_LOSS_WEIGHT:-0}
elif [[ "$FREEZE_BACKBONE" == false ]]; then
    freeze=(--no_freeze_backbone)
    TRAIN_MODE=${TRAIN_MODE:-episodic}
    ITC_LOSS_WEIGHT=${ITC_LOSS_WEIGHT:-1}
else
    echo 'FREEZE_BACKBONE must be true or false' >&2; exit 2
fi
log_grad=()
if [[ "${LOG_GALLERY_GRAD:-true}" == true ]]; then log_grad=(--log_gallery_grad); fi
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
python train.py \
    --name "${EXPERIMENT_NAME:-clip_gallery_${COMPONENTS//,/}}" \
    --dataset_name "$DATASET_NAME" --root_dir "${DATA_ROOT:-./data}" \
    --backbone_checkpoint "$BACKBONE_CHECKPOINT" --gallery_components "$COMPONENTS" \
    "${freeze[@]}" --gallery_train_mode "$TRAIN_MODE" \
    --itc_loss_weight "$ITC_LOSS_WEIGHT" --gallery_loss_weight "${GALLERY_LOSS_WEIGHT:-1}" \
    --optimizer "${OPTIMIZER:-AdamW}" --gallery_lr "${GALLERY_LR:-0.0003}" \
    --gallery_loss_mode "${GALLERY_LOSS_MODE:-gallery}" \
    --gallery_weights 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 \
    --num_epoch "${NUM_EPOCH:-60}" --eval_period "${EVAL_PERIOD:-1}" \
    --gallery_grad_log_period "${GRAD_PERIOD:-100}" "${log_grad[@]}" "$@"
