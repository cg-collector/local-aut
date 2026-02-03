#!/bin/bash
# Example runner for ZeroshotCLIP on CIFAR-100
# Usage: bash scripts/zsclip_cifar.sh vit_b32

set -e
cd "$(dirname "$0")/.."

DATA=${DATA:-/path/to/your/datasets}    # <<== change me
TRAINER=ZeroshotCLIP
DATASET=cifar100
CFG=${1:-vit_b32}                       # one of your configs/trainers/zsclip/*.yaml

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUT=output/evaluation/${TRAINER}/${DATASET}/${CFG}
echo "Saving results to ${OUT}"

python train_caption.py   --root "${DATA}"   --trainer ${TRAINER}   --dataset-config-file configs/datasets/${DATASET}.yaml   --config-file configs/trainers/zsclip/${CFG}.yaml   --output-dir "${OUT}"   --eval-only
