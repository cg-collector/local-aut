# SigLIP2 聚合方法实验结果

## 实验结果汇总

| 方法 | mAP (local) | mAP (global) | mAP (merged) | 说明 |
|------|-------------|--------------|--------------|------|
| **gap** | 7.83% | 83.86% | **82.18%** | GAP聚合（推荐） |
| **mean** | 7.83% | 83.86% | **82.18%** | Mean聚合（等价于GAP） |
| max | 8.14% | 83.86% | 78.21% | Max聚合 |
| old (bug) | 8.14% | 83.86% | 76.95% | 原始有bug的方法 |

## 关键发现

### 1. GAP和Mean方法完全等价
- 两者结果完全一致（7.83% local, 82.18% merged）
- 数学上等价：先平均特征 vs 先平均logits
- **推荐使用GAP方法**（更符合直觉）

### 2. Local分支性能极低（7-8%）
- 远低于global分支（83.86%）
- 说明**预训练的SigLIP2 patch tokens缺乏语义理解能力**
- 可能原因：
  - SigLIP2的训练目标是全局image-level classification
  - Patch tokens在CLS token指导下学习，单独使用时语义不足
  - 没有针对局部特征的监督信号

### 3. 修复确实有效
- Gap/Mean: 82.18% vs Old: 76.95% (**+5.23%提升**)
- 修复了数学bug，但local分支仍然很弱

## 下一步研究方向

### 方案1: 训练局部分支
```bash
# 使用知识蒸馏训练local branch
python train_caption.py \
    --root /path/to/voc2007 \
    --trainer SigLIP2 \
    --dataset-config-file configs/datasets/voc2007_distill.yaml \
    --config-file configs/trainers/SigLIP/voc2007.yaml \
    --output-dir output/train_siglip2_gap \
    MODEL.LOCAL_AGGREGATION gap
```

### 方案2: 改进局部分支结构
- 添加可学习的聚合权重
- 使用注意力机制聚合patch tokens
- 添加专门的local head训练

### 方案3: 多阶段训练
1. 预训练：使用原始SigLIP2
2. 局部微调：固定global branch，只训练local aggregation
3. 联合优化：端到端微调

## 实验文件位置
- 配置: `configs/trainers/SigLIP/voc2007_*.yaml`
- 日志: `eval_*.log`
- 结果: `output/evaluation/siglip_aggregation_test/voc2007_distill/voc2007_*/log.txt`

## 命令
```bash
# 查看结果
bash watch_results.sh

# 重新运行某个方法
bash launch_eval.sh <gap|mean|max|old> <gpu_id>
```

**实验日期**: 2026-02-04
**状态**: ✅ 完成
