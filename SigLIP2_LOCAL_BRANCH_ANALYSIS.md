# SigLIP2 局部分支性能分析报告

## 实验结果总结

| 分支 | mAP | 说明 |
|------|-----|------|
| **Global (CLS)** | 83.86% | 使用预训练CLS token |
| **Local (patches)** | 7.83% | 使用预训练patch tokens（GAP聚合） |
| **Merged** | 82.18% | Global + Local融合 |

## 核心问题分析

### 1. SigLIP2的训练目标

**原始训练**：
- 目标：Image-level classification（图像级分类）
- 损失：基于CLS token的对比学习
- Patch tokens的作用：辅助CLS token学习，而不是独立预测

**结果**：
- CLS token：学习了全局语义表示
- Patch tokens：学习了局部特征，但**没有针对分类目标的监督**

### 2. 当前实现的局限性

查看 `trainers/siglip.py`:
```python
# 第306行：Trainer类定义
@TRAINER_REGISTRY.register()
class SigLIP2(TrainerX):
    """
    只用于 train-free 测试（不建 optimizer/sched）
    """
```

**问题**：
1. **完全train-free**：没有任何fine-tuning
2. **Patch tokens未针对下游任务优化**：直接使用ImageNet预训练权重
3. **简单的聚合方式**：GAP/mean/max都太简单，无法区分patch重要性

### 3. 为什么Local分支这么弱？

**假设1: 缺乏语义对齐**
- Patch tokens在预训练时只用于重建局部区域
- 没有直接优化patch features与text features的对齐
- GAP聚合后语义信息被稀释

**假设2: 目标不匹配**
- SigLIP2: 整体图像分类
- VOC2007: 多标签分类，需要识别多个局部对象
- Patch tokens需要重新学习"什么特征对分类有用"

## 改进方案

### 方案1: 训练Local分支（推荐）

**核心思想**：固定预训练的global branch，只训练local aggregation

```python
# 在trainers/siglip.py中添加
class SigLIP2Trainable(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # 冻结global branch
        for param in self.model.parameters():
            param.requires_grad = False

        # 添加可学习的聚合权重
        self.patch_weights = nn.Parameter(torch.ones(num_patches) / num_patches)
        self.local_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, image):
        # Global: 冻结
        logits_global = self._encode_global(image)

        # Local: 可学习
        patches = self._encode_patches(image)
        patches_only = patches[:, 1:, :]

        # 可学习聚合
        weights = F.softmax(self.patch_weights[:patches_only.size(1)], dim=0)
        patches_aggregated = torch.sum(patches_only * weights.unsqueeze(-1), dim=1)
        patches_aggregated = self.local_proj(patches_aggregated)

        logits_local = (patches_aggregated @ self.text_features.t()) * scale + bias

        return logits_global, logits_local
```

**训练策略**：
```bash
# 第一步：只训练local aggregation
python train_caption.py \
    --root /home/czh/mnt/data/archive/VOC_dataset/ \
    --trainer SigLIP2_Trainable \
    --dataset-config-file configs/datasets/voc2007_distill.yaml \
    --config-file configs/trainers/SigLIP/voc2007_trainable.yaml \
    --output-dir output/siglip2_local_only \
    TRAIN.FREEZE_BACKBONE True \
    MODEL.LOCAL_AGGREGATION gap
```

### 方案2: 注意力聚合

**替换简单GAP为注意力机制**：

```python
class AttentionAggregation(nn.Module):
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, patches):
        # patches: [B, N, D]
        query = self.query.expand(patches.size(0), -1, -1)
        aggregated, _ = self.attention(query, patches, patches)
        return aggregated.squeeze(1)  # [B, D]
```

### 方案3: 两阶段训练

**Stage 1: Local Pre-training**
```bash
# 固定global，只训练local
python train_caption.py \
    --output-dir output/stage1_local \
    TRAIN.FREEZE_GLOBAL True \
    TRAIN.FREEZE_BACKBONE True \
    MODEL.TRAIN_LOCAL_AGGREGATION True
```

**Stage 2: Joint Fine-tuning**
```bash
# 联合优化
python train_caption.py \
    --output-dir output/stage2_joint \
    --resume output/stage1_local/best_model.pth \
    TRAIN.FREEZE_GLOBAL False \
    TRAIN.LR 1e-5
```

### 方案4: 知识蒸馏

**使用global branch作为teacher**：

```python
class SigLIP2Distillation(nn.Module):
    def forward(self, image):
        logits_global, logits_local = self.model(image)

        # 蒸馏loss: 让local分支学习global的知识
        distill_loss = F.kl_div(
            F.log_softmax(logits_local / T, dim=1),
            F.softmax(logits_global.detach() / T, dim=1),
            reduction='batchmean'
        ) * T * T

        # 分类loss
        cls_loss = self.criterion(logits_local, labels)

        return cls_loss + alpha * distill_loss
```

## 实施建议

### 立即尝试（高优先级）

1. **创建可训练的local aggregation版本**
   ```bash
   cp trainers/siglip.py trainers/siglip_trainable.py
   # 添加可学习的聚合参数
   ```

2. **运行训练实验**
   - 使用VOC2007训练集
   - 固定backbone，只训练local head
   - 预期local分支 mAP > 50%

3. **对比不同聚合方法**
   - GAP (baseline)
   - Learnable weights
   - Attention
   - Transformer encoder

### 中期优化（中优先级）

1. **尝试知识蒸馏**
2. **多阶段训练**
3. **数据增强（针对局部特征）**

### 长期研究（低优先级）

1. **设计专门的local branch架构**
2. **探索patch selection机制**
3. **结合对象检测的patch proposals**

## 实验计划

```bash
# Week 1: 可学习聚合
bash scripts/train_siglip_local.sh gap learnable

# Week 2: 注意力聚合
bash scripts/train_siglip_local.sh attention

# Week 3: 蒸馏训练
bash scripts/train_siglip_distill.sh

# Week 4: 联合优化
bash scripts/train_siglip_joint.sh
```

## 预期效果

| 方法 | 预期 Local mAP | 预期 Merged mAP |
|------|----------------|-----------------|
| 当前 (GAP, train-free) | 7.83% | 82.18% |
| 可学习聚合 | 30-50% | 85-88% |
| 注意力聚合 | 40-60% | 86-90% |
| 知识蒸馏 | 50-70% | 87-91% |

## 关键代码位置

- 当前实现: `trainers/siglip.py` (line 19-157)
- Trainer类: `trainers/siglip.py` (line 306+)
- 配置文件: `configs/trainers/SigLIP/voc2007.yaml`
- 训练入口: `train_caption.py`

---

**报告日期**: 2026-02-04
**状态**: 待实施训练方案
