#!/bin/bash

cd ..

# custom config
DATA=/home/czh/mnt/data/archive/VOC_dataset/ #后续想将VOC_dataset改名还没测试
TRAINER=ZeroshotCLIP

DATASET=$1
CFG=$2  # config file

# export CUDA_VISIBLE_DEVICES=0

DIR=output/evaluation/${TRAINER}/${DATASET}/${CFG}
# if [ -d "$DIR" ]; then
#     echo "Results are available in ${DIR}. Skip this job"
# else
    echo "Run this job and save the output to ${DIR}"
    python train_caption.py \
    --root ${DATA} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/zsclip/${CFG}.yaml \
    --output-dir ${DIR} \
    --eval-only
# fi

# bash zsclip.sh voc2007_distill rn50
# bash zsclip.sh voc2007_distill vit_b32
# bash zsclip.sh cifar100 vit_b32_cifar100
# bash zsclip.sh imagenet vit_b32_single
# CUDA_VISIBLE_DEVICES=1 bash zsclip.sh cifar100 vit_b32_single



