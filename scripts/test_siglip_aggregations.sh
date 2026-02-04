#!/bin/bash

# 测试不同的局部特征聚合方法
# 用于验证修复是否有效

DATA=/path/to/your/data  # 修改为你的数据路径

# 方法列表
METHODS=("gap" "mean" "max" "old")

echo "========================================"
echo "测试SigLIP2局部特征聚合方法"
echo "========================================"

for METHOD in "${METHODS[@]}"; do
    echo ""
    echo "========================================"
    echo "测试方法: $METHOD"
    echo "========================================"

    # 修改配置文件中的聚合方法
    # 注意：需要在配置文件中添加 MODEL.LOCAL_AGGREGATION 参数

    python tools/eval.py \
        --config-file configs/trainers/SigLIP/voc2007.yaml \
        --trainer SigLIP2_Fixed \
        --eval-only \
        MODEL.LOCAL_AGGREGATION $METHOD \
        DATA.DATA_ROOT $DATA \
        2>&1 | tee output_eval_siglip2_${METHOD}_voc2007.log

    echo "结果已保存到: output_eval_siglip2_${METHOD}_voc2007.log"
done

echo ""
echo "========================================"
echo "所有测试完成！"
echo "========================================"
echo ""
echo "请对比各方法的 mAP score:"
echo "  - old: 有bug的原始方法（预期很差）"
echo "  - gap: GAP-style聚合（推荐）"
echo "  - mean: logits层面平均"
echo "  - max: logits层面最大值"
