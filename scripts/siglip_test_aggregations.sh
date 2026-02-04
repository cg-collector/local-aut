#!/bin/bash
# SigLIP2 聚合方法对比测试
# 用法: bash siglip_test_aggregations.sh <DATASET> <CFG>

source ~/anaconda3/etc/profile.d/conda.sh
conda activate siglip2

DATA=/home/czh/mnt/data/archive/VOC_dataset/
TRAINER=SigLIP2
DATASET=$1
CFG=$2
CFG_FILE="configs/trainers/SigLIP/${CFG}.yaml"
CFG_BACKUP="configs/trainers/SigLIP/${CFG}.yaml.backup"

echo "========================================"
echo "SigLIP2 聚合方法对比测试"
echo "数据集: ${DATASET}"
echo "配置: ${CFG}"
echo "========================================"

# 备份原始配置文件
cp ${CFG_FILE} ${CFG_BACKUP}
echo "✅ 已备份配置文件: ${CFG_BACKUP}"

# 测试不同的聚合方法
METHODS=("gap" "mean" "max" "old")

for METHOD in "${METHODS[@]}"; do
    echo ""
    echo "========================================"
    echo "测试聚合方法: ${METHOD}"
    echo "========================================"

    # 修改配置文件中的聚合方法
    sed -i "s/LOCAL_AGGREGATION.*/LOCAL_AGGREGATION: \"${METHOD}\"  # 聚合方法: 'gap'\/'mean'\/'max'\/'old'/" ${CFG_FILE}

    DIR=output/evaluation/siglip_aggregation_test/${DATASET}/${CFG}_${METHOD}

    python train_caption.py \
        --root ${DATA} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file ${CFG_FILE} \
        --output-dir ${DIR} \
        --eval-only

    echo ""
    echo "✅ ${METHOD} 方法测试完成"
    echo "结果保存在: ${DIR}"
    if [ -f "${DIR}/log.txt" ]; then
        echo "mAP结果:"
        grep "mAP score" ${DIR}/log.txt | tail -5
    fi
done

# 恢复原始配置文件
mv ${CFG_BACKUP} ${CFG_FILE}
echo ""
echo "✅ 已恢复原始配置文件"

echo ""
echo "========================================"
echo "所有测试完成！"
echo "========================================"
echo ""
echo "完整结果对比："
for METHOD in "${METHODS[@]}"; do
    DIR=output/evaluation/siglip_aggregation_test/${DATASET}/${CFG}_${METHOD}/log.txt
    if [ -f "$DIR" ]; then
        echo ""
        echo "方法: ${METHOD}"
        grep "mAP score" $DIR | tail -5
    fi
done
