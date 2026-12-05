#!/usr/bin/env bash
# Place in clip-irra/ (verified against f6a1284e41e316d23ae8ee6233508d72a6a323c0).
# Usage: bash run_gallery_sweep_v3.sh A|B|AB|ALL [01 02 ... 10]
# DRY_RUN=1 prints commands without starting training.
set -euo pipefail
cd "$(dirname "$0")"

family=${1:-}
case "$family" in A|B|AB|ALL) ;; *) echo "Usage: bash $0 A|B|AB|ALL [01 ... 10]" >&2; exit 2;; esac
shift
ids=("$@")
if ((${#ids[@]} == 0)); then ids=(01 02 03 04 05 06 07 08 09 10); fi
for id in "${ids[@]}"; do
    [[ "$id" =~ ^(0[1-9]|10)$ ]] || { echo "Invalid config ID: $id (use 01..10)" >&2; exit 2; }
done
DRY_RUN=${DRY_RUN:-0}

BACKBONE_CHECKPOINT=${BACKBONE_CHECKPOINT:-/kaggle/input/models/hoanggv/clip-irra-rstp/pytorch/default/3/best.pth}
DATASET_NAME=${DATASET_NAME:-RSTPReid}
DATA_ROOT=${DATA_ROOT:-/kaggle/input/datasets/hoanggv/tbps-benchmark/benchmark}
OUTPUT_DIR=${OUTPUT_DIR:-logs/gallery_sweep}
CACHE_DIR=${CACHE_DIR:-.gallery_cache}
NUM_EPOCH=${NUM_EPOCH:-10}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-1}
EVAL_PERIOD=${EVAL_PERIOD:-1}
VAL_DATASET=${VAL_DATASET:-test}
SEED=${SEED:-1}
QUERY_BATCH=${QUERY_BATCH:-4}
EVAL_QUERY_BATCH=${EVAL_QUERY_BATCH:-4}
EXTRACT_BATCH=${EXTRACT_BATCH:-128}
CHUNK_SIZE=${CHUNK_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}
GRAD_PERIOD=${GRAD_PERIOD:-500}
PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
[[ "$VAL_DATASET" == val || "$VAL_DATASET" == test ]] || { echo 'VAL_DATASET must be val or test' >&2; exit 2; }
if (( NUM_EPOCH <= WARMUP_EPOCHS || EVAL_PERIOD < 1 || EVAL_PERIOD > NUM_EPOCH || NUM_EPOCH % EVAL_PERIOD != 0 )); then
    echo 'Require NUM_EPOCH > WARMUP_EPOCHS and EVAL_PERIOD to divide NUM_EPOCH' >&2; exit 2
fi

run_one() {
    local f=$1 id=$2 components=$1
    [[ "$f" != AB ]] || components=A,B
    # Fixed optimization; vary only the gallery architecture and evidence.
    local width=64 hidden=32 edge=16 cluster=64 neighbors=16 num_clusters=0 tag
    case "$f:$id" in
        *:01) tag=reference;;
        A:02) tag=L16; cluster=16;;
        A:03) tag=L32; cluster=32;;
        A:04) tag=L128; cluster=128;;
        A:05) tag=L256; cluster=256;;
        A:06) tag=mlp32; width=32;;
        A:07) tag=mlp128; width=128;;
        A:08) tag=h16; hidden=16;;
        A:09) tag=h64; hidden=64;;
        A:10) tag=C1; num_clusters=1;;
        B:02) tag=K4; neighbors=4;;
        B:03) tag=K8; neighbors=8;;
        B:04) tag=K32; neighbors=32;;
        B:05) tag=K64; neighbors=64;;
        B:06) tag=L32; cluster=32;;
        B:07) tag=L128; cluster=128;;
        B:08) tag=edge8; edge=8;;
        B:09) tag=edge32; edge=32;;
        B:10) tag=C1; num_clusters=1;;
        AB:02) tag=L32; cluster=32;;
        AB:03) tag=L128; cluster=128;;
        AB:04) tag=K8; neighbors=8;;
        AB:05) tag=K32; neighbors=32;;
        AB:06) tag=L32_K8; cluster=32; neighbors=8;;
        AB:07) tag=L128_K32; cluster=128; neighbors=32;;
        AB:08) tag=h64; hidden=64;;
        AB:09) tag=edge32; edge=32;;
        AB:10) tag=mlp128; width=128;;
        *) echo "Invalid family/config $f:$id" >&2; exit 2;;
    esac
    local name="sweep_${f}_${id}_${tag}_seed${SEED}"
    local -a cmd=("$PYTHON" train.py
        --name "$name" --output_dir "$OUTPUT_DIR"
        --dataset_name "$DATASET_NAME" --root_dir "$DATA_ROOT"
        --backbone_checkpoint "$BACKBONE_CHECKPOINT"
        --gallery_components "$components" --freeze_backbone --gallery_train_mode full
        --itc_loss_weight 0 --gallery_loss_weight 1
        --optimizer AdamW --gallery_lr 0.0003 --gallery_weight_decay 0.0001 --lr-total-epochs 60
        --gallery_loss_mode gallery
        --gallery_temperature 0.5 --score_norm zscore
        --gallery_select_weight 0.5 --gallery_weights 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1
        --gallery_num_clusters "$num_clusters" --gallery_cluster_size "$cluster" --gallery_kmeans_iters 20
        --gallery_neighbors "$neighbors" --gallery_hidden_dim "$hidden" --gallery_edge_dim "$edge"
        --gallery_mlp_width "$width" --gallery_chunk_size "$CHUNK_SIZE"
        --gallery_query_batch_size "$QUERY_BATCH" --gallery_eval_query_batch_size "$EVAL_QUERY_BATCH"
        --test_batch_size "$EXTRACT_BATCH" --num_workers "$NUM_WORKERS"
        --gallery_cache_dir "$CACHE_DIR" --gallery_seed "$SEED" --gallery_activation_checkpoint
        --num_epoch "$NUM_EPOCH" --warmup_epochs "$WARMUP_EPOCHS" --lrscheduler cosine
        --eval_period "$EVAL_PERIOD" --val_dataset "$VAL_DATASET"
        --log_gallery_grad --gallery_grad_log_period "$GRAD_PERIOD")
    printf '\n[%s] L=%s K=%s C=%s h=%s edge=%s width=%s\n' "$name" "$cluster" "$neighbors" "$num_clusters" "$hidden" "$edge" "$width"
    printf '%q ' "${cmd[@]}"; printf '\n'
}

families=("$family")
[[ "$family" != ALL ]] || families=(A B AB)
for f in "${families[@]}"; do
    for id in "${ids[@]}"; do run_one "$f" "$id"; done
done
