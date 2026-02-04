# SigLIP2 局部特征增强修复 - TODO清单

## 当前状态
- ✅ 问题已定位：`trainers/siglip.py:124-126` 的数学bug
- ✅ 根因已分析：`sum(logits * softmax(logits))` 导致预测拉平
- ✅ 修复已实现：`trainers/siglip_fixed.py`
- ✅ 分析已提交：commit 964f13a
- ✅ **实验结果已找到**：`output_eval_siglip2_fixed_voc2007.log`
- ⏳ **待验证：测试新的聚合方法**

## 实验数据来源

**文件位置**: `output_eval_siglip2_fixed_voc2007.log` (第236-239行)

```
mAP score default: 83.86  ← 全局分支
mAP score aux: 8.14       ← 局部分支 (使用有bug的聚合方法)
mAP score merged: 76.95   ← 融合结果
```

这是排除CLS token后的结果，说明仅修复CLS token还不够，必须修复聚合方法。

---

## 立即执行任务（高优先级）

### 1. 测试修复效果
```bash
cd /home/czh/mnt/TaI-DPT

# 方法1：直接测试（推荐）
python tools/eval.py \
    --config-file configs/trainers/SigLIP/voc2007.yaml \
    --trainer SigLIP2_Fixed \
    --eval-only \
    MODEL.LOCAL_AGGREGATION gap \
    DATA.DATA_ROOT /path/to/voc2007

# 方法2：使用测试脚本
cd scripts/
bash test_siglip_aggregations.sh
```

**预期结果**：
- `old`方法（有bug）: mAP ≈ 8%
- `gap`方法（修复）: mAP > 80%
- `mean`方法: mAP > 80%
- `max`方法: 待测试

### 2. 对比分析
创建对比表格：
| 方法 | mAP (local) | mAP (global) | mAP (merged) |
|------|-------------|--------------|--------------|
| old (bug) | 8.14 | 83.86 | 76.95 |
| gap | ? | ? | ? |
| mean | ? | ? | ? |
| max | ? | ? | ? |

---

## 后续任务（中优先级）

### 3. 如果验证成功

#### 3.1 更新主文件
```bash
# 备份原文件
cp trainers/siglip.py trainers/siglip.py.bak

# 应用修复（需要手动操作）
# 将 siglip_fixed.py 中的正确实现复制到 siglip.py
```

需要修改的关键代码：
```python
# trainers/siglip.py line 124-126
# 旧代码（有bug）：
logits_tok = (patches_only @ self.text_features.t()) * scale + bias
w = torch.softmax(logits_tok, dim=1)
logits_local = torch.sum(logits_tok * w, dim=1)

# 新代码（修复）：
patches_aggregated = torch.mean(patches_only, dim=1)
logits_local = (patches_aggregated @ self.text_features.t()) * scale + bias
```

#### 3.2 修复其他trainer文件
同样的问题存在于：
- [ ] `trainers/zsclip.py:389-391`
- [ ] `trainers/customclip.py:153-155`
- [ ] `trainers/zsclip copy.py:384-386`

#### 3.3 重新评估baseline
```bash
# VOC2007
bash scripts/zsclip.sh voc2007_distill rn50

# COCO2014
bash scripts/zsclip.sh coco2014_distill rn50

# NUS-WIDE
bash scripts/zsclip.sh nuswide_distill rn50
```

### 4. 重新评估SigLIP2
```bash
bash scripts/siglip_eval_fixed.sh
```

---

## 进阶优化（低优先级）

### 5. 探索更好的聚合方法

如果基础修复work，可以尝试：
- [ ] Top-K平均（k=3, 5, 10）
- [ ] 类别独立的注意力机制
- [ ] 学习型融合权重
- [ ] 空间约束的patch选择

### 6. 可视化分析
- [ ] 可视化patch注意力权重
- [ ] 对比不同方法的空间激活图
- [ ] 分析哪些patches贡献最大

### 7. 论文更新
如果发现性能提升：
- [ ] 更新实验结果的表格
- [ ] 添加消融实验（不同聚合方法）
- [ ] 更新GitHub repo的README

---

## Git分支管理

### 推荐工作流

```bash
# 创建实验分支
git checkout -b experiment/siglip-fix-validation

# 进行实验和修改
# ...

# 提交实验结果
git add output_eval_siglip2_*.log
git commit -m "exp: 测试GAP聚合方法结果"

# 如果成功，合并回主分支
git checkout master
git merge experiment/siglip-fix-validation

# 如果失败，保留分支继续调试
```

### 重要commit记录
- `964f13a`: 发现bug并创建修复版本
- `eea54ce`: 排除CLS token的修复（正确但不完整）
- 下一个commit: 实验验证结果

---

## 如何使用此TODO

### 断连后的恢复步骤

1. **查看分析报告**
```bash
cat SigLIP2_ANALYSIS_REPORT.md
```

2. **查看当前状态**
```bash
git log --oneline -5
git status
```

3. **继续TODO中的任务**
从"立即执行任务"开始

4. **定期提交进度**
```bash
git add -A
git commit -m "wip: [具体做了什么]"
```

---

## 快速参考

### 关键文件
- **分析报告**: `SigLIP2_ANALYSIS_REPORT.md`
- **修复实现**: `trainers/siglip_fixed.py`
- **原始实现**: `trainers/siglip.py` (line 124-126)
- **验证脚本**: `analyze_local_aggregation.py`
- **测试脚本**: `scripts/test_siglip_aggregations.sh`

### 关键命令
```bash
# 运行分析
python analyze_local_aggregation.py

# 测试修复
python tools/eval.py --config-file configs/trainers/SigLIP/voc2007.yaml \
    --trainer SigLIP2_Fixed --eval-only MODEL.LOCAL_AGGREGATION gap

# 查看git历史
git log --oneline --all

# 查看diff
git show 964f13a  # 查看bug修复commit
```

### 数据路径
根据你的环境修改：
```bash
export DATAROOT=/path/to/your/data
```

---

**最后更新**: 2026-02-04
**状态**: 待实验验证
**预计时间**: 1-2小时完成验证
