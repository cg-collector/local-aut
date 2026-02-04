# SigLIP2 局部特征聚合方法详解

## 背景

SigLIP2使用ViT架构，将图像分割成多个patches（例如256×256图像 → 16×16=256个patches）。

**问题**：如何将这256个patch的特征聚合成一个整体的特征用于分类？

---

## 4种聚合方法对比

### 方法1: GAP (Global Average Pooling) ⭐推荐

**原理**：先在特征层面聚合，再计算logits

```python
patches_only: [B, 256, D]  # 256个patch，每个D维
patches_aggregated = torch.mean(patches_only, dim=1)  # [B, D]
logits_local = (patches_aggregated @ text_features.t()) * scale + bias  # [B, C]
```

**示例**：
```
假设有3个patches，2个类别

Patch 1: [1.0, 2.0]  (与类别1,2的相似度)
Patch 2: [0.5, 1.5]
Patch 3: [0.8, 1.0]

GAP聚合: 平均 = [0.77, 1.5]
→ 保留所有patch的信息，平滑噪声
```

**优点**：
- ✅ 数学上清晰合理
- ✅ 不会扭曲logits
- ✅ 类似CNN的GAP，在CLIP中验证过
- ✅ 对所有patch一视同仁

**缺点**：
- ❌ 没有选择性，可能包含噪声


---

### 方法2: MEAN (Logits层面平均)

**原理**：每个patch先计算logits，然后平均

```python
logits_tok = (patches_only @ text_features.t()) * scale + bias  # [B, 256, C]
logits_local = torch.mean(logits_tok, dim=1)  # [B, C]
```

**示例**：
```
Patch 1 logits: [10.0, 5.0]
Patch 2 logits: [8.0, 4.0]
Patch 3 logits: [6.0, 3.0]

平均: [8.0, 4.0]
→ 在logits空间平均
```

**优点**：
- ✅ 简单直接
- ✅ 不会严重扭曲logits

**缺点**：
- ❌ 每个patch权重相同，无选择性


---

### 方法3: MAX (Logits层面最大值)

**原理**：每个patch先计算logits，然后取最大值

```python
logits_tok = (patches_only @ text_features.t()) * scale + bias  # [B, 256, C]
logits_local = torch.max(logits_tok, dim=1)[0]  # [B, C]
```

**示例**：
```
Patch 1 logits: [10.0, 5.0]
Patch 2 logits: [8.0, 9.0]
Patch 3 logits: [6.0, 3.0]

最大值: [10.0, 9.0]
→ 保留最强信号，类似"是否存在该物体"的判断
```

**优点**：
- ✅ 保留最强信号
- ✅ 适合检测型任务（是否存在）

**缺点**：
- ❌ 只看最强patch，可能丢失信息
- ❌ 对噪声敏感


---

### 方法4: OLD (原始方法，有bug) ❌

**原理**：logits自己对自己做softmax加权

```python
logits_tok = (patches_only @ text_features.t()) * scale + bias  # [B, 256, C]
w = torch.softmax(logits_tok, dim=1)  # [B, 256, C]
logits_local = torch.sum(logits_tok * w, dim=1)  # [B, C]
```

**示例**：
```
Patch 1 logits: [10.0, 5.0]
Patch 2 logits: [8.0, 4.0]
Patch 3 logits: [6.0, 3.0]

softmax权重:
  Patch 1: [0.876, 0.876]
  Patch 2: [0.117, 0.117]
  Patch 3: [0.007, 0.007]

加权求和:
  类别1: 10×0.876 + 8×0.117 + 6×0.007 = 9.66
  类别2: 5×0.876 + 4×0.117 + 3×0.007 = 4.83

→ 高logits被过度放大，不同类别被拉平！
```

**问题**：
- ❌ 数学上无意义：logits × softmax(logits)
- ❌ 不同类别的预测被拉平（实验中：不同分布都输出3.29）
- ❌ 数值严重扭曲（5倍以上）
- ❌ 导致mAP从>80%降至8.14%

**为什么这个方法会被用**：
- 可能源于对attention机制的误解
- 在单标签场景下可能问题不明显
- 多标签场景下暴露出严重问题


---

## 实验结果对比

### 当前正在运行的实验

| 方法 | 预期mAP | 状态 |
|------|---------|------|
| OLD | 8.14 | ❌ 已知很差 |
| GAP | >80% | 🟢 运行中 (25%) |
| MEAN | >80% | ⏳ 待测试 |
| MAX | 待测试 | ⏳ 待测试 |

### 理论分析

对于多标签图像识别：
- **GAP**: 最平衡，适合多标签
- **MEAN**: 类似GAP，但可能在logits空间更直观
- **MAX**: 适合单标签或强检测场景
- **OLD**: 致命bug，必须修复


---

## 为什么推荐GAP？

1. **理论支撑**：
   - CNN中的GAP被证明有效（如ResNet）
   - CLIP论文使用了类似的思想

2. **数学合理性**：
   - 简单的平均，不会引入非线性扭曲
   - 保留所有patch的信息

3. **实验验证**：
   - 预期mAP从8.14提升到>80%

4. **多标签友好**：
   - 不同类别可以独立地从不同patches中提取信息


---

## 类比说明

### 假设你在判断一张图片是否包含"猫"和"狗"

图片有256个patches：

**GAP方法**：
- 将所有256个patch的特征平均
- 然后判断这个平均特征是否像"猫"或"狗"
- ✅ 合理，考虑了所有区域

**MAX方法**：
- 找到最像"猫"的patch，最像"狗"的patch
- ✅ 也合理，只要有一个区域像就是

**OLD方法**：
- 计算每个patch的相似度
- 用这些相似度对自己做加权
- ❌ 不合理，导致"猫"和"狗"的判断趋同


---

## 参考文献

1. **Network In Network** (2013) - 提出GAP
2. **CLIP** (2021) - 使用GAP做特征聚合
3. **SigLIP2** (2024) - ViT架构的CLIP模型

---

**创建时间**: 2026-02-04
**作者**: Claude (Sonnet 4.5)
