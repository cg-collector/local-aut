#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate siglip2

METHOD=$1
GPU=$2
DATASET=${3:-voc2007_distill}
CFG=${4:-voc2007}
DATA=/home/czh/mnt/data/archive/VOC_dataset/
TRAINER=SigLIP2

BASE_CFG="configs/trainers/SigLIP/${CFG}.yaml"
TEMP_CFG="configs/trainers/SigLIP/${CFG}_${METHOD}.yaml"

echo "Running ${METHOD} on GPU ${GPU}"

sed "s/LOCAL_AGGREGATION.*/LOCAL_AGGREGATION: \"${METHOD}\"/" ${BASE_CFG} > ${TEMP_CFG}

DIR=output/evaluation/siglip_aggregation_test/${DATASET}/${CFG}_${METHOD}

export CUDA_VISIBLE_DEVICES=${GPU}

python train_caption.py --root ${DATA} --trainer ${TRAINER} --dataset-config-file configs/datasets/${DATASET}.yaml --config-file ${TEMP_CFG} --output-dir ${DIR} --eval-only

echo "Done ${METHOD}"
if [ -f "${DIR}/log.txt" ]; then
    grep "mAP score" ${DIR}/log.txt | tail -5
fi
