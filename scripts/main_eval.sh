#!/bin/bash

cd ..

# custom config
DATA=/home/czh/mnt/data/archive/VOC_dataset/
TRAINER=ZeroshotCLIP #记得改回来
EVAL_TRAINER=zsclip
EVAL_CFG=vit_b32_single

DATASET=$1
CFG=$2  # config file
CTP=$3  # class token position (end or middle)
NCTX=$4  # number of context tokens
CSC=$5  # class-specific context (False or True)
run_ID=$6

for SEED in 1
do
    DIR=output/evaluation/${run_ID}/${TRAINER}/${CFG}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}
    echo "Run this job andsave the output to ${DIR}"
    python train_caption.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ZeroshotCLIP \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${EVAL_TRAINER}/${EVAL_CFG}.yaml \
    --output-dir ${DIR}\
    --model-dir output_0/${run_ID}/${TRAINER}/${CFG}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}\
    --eval-only \
    TRAINER.Caption.N_CTX ${NCTX} \
    TRAINER.Caption.CSC ${CSC} \
    TRAINER.Caption.CLASS_TOKEN_POSITION ${CTP}
    # fi
done
# output_0/voc2007asl_new_loss/ZeroshotCLIP/vit_b32_voc2007_asl/nctx16_cscFalse_ctpend/seed1/log.txt
 #${TRAINER}现在暂时固定为zeroshotln

# bash main_eval.sh voc2007 rn50_voc2007 end 16 False voc2007
# bash main_eval.sh voc2007 vit_b32_voc2007 end 16 False voc2007

# bash main_eval.sh voc2007 rn50_voc2007 end 16 False voc2007
# bash main_eval.sh voc2007 vit_b32_voc2007_asl end 16 False voc2007asl

# bash main_eval.sh imagenet vit_b32_single end 16 False 

# bash main_eval.sh cifar100 vit_b32_voc2007 end 16 False wo_sup
# CUDA_VISIBLE_DEVICES=0 bash main_eval.sh cifar100 vit_b32_coco2014_11 end 16 False soft_label