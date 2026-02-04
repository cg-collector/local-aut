#!/bin/bash
# SigLIP2 修复后评估脚本

source ~/anaconda3/etc/profile.d/conda.sh
conda activate siglip2

DATA=/home/czh/mnt/data/archive/VOC_dataset/
TRAINER=SigLIP2
DATASET=$1
CFG=$2

DIR=output/evaluation/${TRAINER}/${DATASET}/${CFG}_fixed

echo "========================================"
echo "SigLIP2 Evaluation (修复后: 排除 CLS)"
echo "数据集: ${DATASET}"
echo "配置: ${CFG}"
echo "输出: ${DIR}"
echo "========================================"

python train_caption.py \
    --root ${DATA} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/SigLIP/${CFG}.yaml \
    --output-dir ${DIR} \
    --eval-only

echo ""
echo "测试完成！"
