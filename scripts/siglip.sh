#!/bin/bash

cd ..
source ~/anaconda3/etc/profile.d/conda.sh
conda activate siglip2

# custom config
DATA=/home/czh/mnt/data/archive/VOC_dataset/ #后续想将VOC_dataset改名还没测试
TRAINER=SigLIP2

DATASET=$1
CFG=$2  # config file

# export CUDA_VISIBLE_DEVICES=0

DIR=output/evaluation/${TRAINER}/${DATASET}/${CFG}_fixed
# if [ -d "$DIR" ]; then
#     echo "Results are available in ${DIR}. Skip this job"
# else
    echo "Run this job and save the output to ${DIR}"
    python train_caption.py \
    --root ${DATA} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/SigLIP/${CFG}.yaml \
    --output-dir ${DIR} \
    --eval-only
# fi

# CUDA_VISIBLE_DEVICES=1 bash zsclip.sh cifar100 single
