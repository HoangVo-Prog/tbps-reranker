#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SOURCE_DATASET:?Set SOURCE_DATASET (CUHK-PEDES, ICFG-PEDES, RSTPReid)}"
: "${CONFIG_FILE:?Set CONFIG_FILE to the source run configs.yaml}"
: "${CHECKPOINT:?Set CHECKPOINT to the source checkpoint}"
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
for target in CUHK-PEDES ICFG-PEDES RSTPReid; do
    if [[ "$target" != "$SOURCE_DATASET" ]]; then
        python test.py --config_file "$CONFIG_FILE" --checkpoint "$CHECKPOINT" \
            --eval_dataset_name "$target" --root_dir "${DATA_ROOT:-./data}" "$@"
    fi
done
