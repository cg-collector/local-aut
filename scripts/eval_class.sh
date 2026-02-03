#!/bin/bash

cd ..

# custom config
DATA=/home/czh/mnt/data/archive/VOC_dataset/
TRAINER=ZeroshotCLIP_LN

DATASET=$1
CFG=$2  # config file
CTP=$3  # class token position (end or middle)
NCTX=$4  # number of context tokens
CSC=$5  # class-specific context (False or True)
run_ID=$6

export CUDA_VISIBLE_DEVICES=1

for SEED in 1
do
    DIR=output/evaluation/${run_ID}/${TRAINER}/${CFG}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}
    echo "Run this job andsave the output to ${DIR}"
    python train_caption.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/zsclip/vit_b32_single.yaml \
    --output-dir ${DIR}\
    --model-dir output/${run_ID}/${TRAINER}/${CFG}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}\
    --eval-only \
    TRAINER.Caption.N_CTX ${NCTX} \
    TRAINER.Caption.CSC ${CSC} \
    TRAINER.Caption.CLASS_TOKEN_POSITION ${CTP}
    # fi
done




# CUDA_VISIBLE_DEVICES=1  bash eval_class.sh cifar100 vit_b32_coco2014 end 16 False coco2014-ln-last4
# CUDA_VISIBLE_DEVICES=1  bash eval_class.sh imagenet vit_b32_voc2007_bce end 16 False voc2007-ln-last12