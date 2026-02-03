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

# export CUDA_VISIBLE_DEVICES=1

for SEED in 1 
do
    DIR=output/${run_ID}/${TRAINER}/${CFG}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}
    # if [ -d "$DIR" ]; then
    #     echo "Results are available in ${DIR}. Skip this job"
    # else
        echo "Run this job and save the output to ${DIR}"
        python train_caption.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
        --output-dir ${DIR} \
        TRAINER.Caption.N_CTX ${NCTX} \
        TRAINER.Caption.CSC ${CSC} \
        TRAINER.Caption.CLASS_TOKEN_POSITION ${CTP}
    # fi
done


# bash main.sh voc2007 rn50_voc2007 end 16 False voc2007
# bash main.sh voc2007 vit_b32_voc2007 end 16 False voc2007

# CUDA_VISIBLE_DEVICES=0  bash main.sh voc2007 vit_b32_voc2007_rank end 16 False voc2007-ln-last4
# CUDA_VISIBLE_DEVICES=1  bash main.sh voc2007 vit_b32_voc2007_rank end 16 False voc2007-ln-last4

# CUDA_VISIBLE_DEVICES=0  bash main.sh coco2014 vit_b32_coco2014 end 16 False coco2014-ln-last4
# CUDA_VISIBLE_DEVICES=0  bash main.sh voc2007 vit_b32_voc2007 end 16 False sup_1_self_1_voc2007-ln-last4

# CUDA_VISIBLE_DEVICES=1  bash main.sh voc2007 vit_b32_voc2007_11 end 16 False 

# CUDA_VISIBLE_DEVICES=0  bash main.sh voc2007 vit_b32_voc2007_11 end 16 False soft_label_gg

# CUDA_VISIBLE_DEVICES=0  bash main.sh voc2007 vit_b32_voc2007_bce end 16 False
# CUDA_VISIBLE_DEVICES=1  bash main.sh voc2007 vit_b32_voc2007_bce end 16 False
