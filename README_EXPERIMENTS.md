# SigLIP2 实验工作文档索引

## 🎯 快速导航

### 实验结果（最重要）
- [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) - **从这里开始！** 实验总结报告
- [AGGREGATION_RESULTS.md](AGGREGATION_RESULTS.md) - 结果汇总表
- [AGGREGATION_METHODS_EXPLAINED.md](AGGREGATION_METHODS_EXPLAINED.md) - 4种方法详解（图文并茂）

### 深入分析
- [SigLIP2_LOCAL_BRANCH_ANALYSIS.md](SigLIP2_LOCAL_BRANCH_ANALYSIS.md) - 为什么local分支这么弱？
- [TODO_SIGLIP_FIX.md](TODO_SIGLIP_FIX.md) - Bug发现和修复历史

---

## 📊 核心结果（30秒看懂）

| 聚合方法 | Global mAP | Local mAP | Merged mAP | 推荐 |
|---------|-----------|-----------|------------|------|
| **GAP** ⭐ | 83.86% | 7.83% | **82.18%** | ✅ 最优 |
| MEAN | 83.86% | 7.83% | 82.18% | ✅ 等价于GAP |
| MAX | 83.86% | 8.14% | 78.21% | ⚠️ 次优 |
| OLD (bug) ❌ | 83.86% | 8.14% | 76.95% | ❌ 有bug |

**关键发现**:
- ✅ 修复bug后提升 **+5.23%**
- ⚠️ Local分支性能很低（7.83%），需要训练
- 🎯 GAP和MEAN数学等价，是最佳简单方法

---

## 🚀 快速开始

### 查看实验结果
```bash
# 一键查看所有结果
bash watch_results.sh

# 查看详细结果
cat logs/eval_logs/eval_gap.log

# 查看历史日志
cat logs/history/output_eval_siglip2_fixed_voc2007.log
```

### 重新运行评估
```bash
# 在GPU 0上评估GAP方法
bash launch_eval.sh gap 0

# 在GPU 1上评估其他方法
bash launch_eval.sh mean 1
bash launch_eval.sh max 1
bash launch_eval.sh old 1
```

### 训练Local分支（下一步）
```bash
# 训练可学习的聚合方法
bash scripts/train_siglip_local.sh learnable 0

# 训练注意力聚合
bash scripts/train_siglip_local.sh attention 1
```

---

## 📁 文件说明

### 目录结构（整理后）
```
/home/czh/mnt/TaI-DPT/
├── logs/                          # 实验日志（已整理）
│   ├── eval_logs/                 # ✅ 当前实验日志
│   │   ├── eval_gap.log
│   │   ├── eval_mean.log
│   │   ├── eval_max.log
│   │   └── eval_old.log
│   └── history/                   # 历史重要日志
│
├── logs_archive/                  # 归档的旧日志
│   └── old_logs/                  # 失败的实验日志
│
├── scripts/                       # 训练脚本
│   ├── train_siglip_local.sh      # 训练local分支
│   ├── siglip*.sh                 # SigLIP相关脚本
│   └── zsclip*.sh                 # Zero-shot CLIP脚本
│
├── launch_eval.sh                 # 快速评估脚本
├── watch_results.sh               # 监控脚本
└── cleanup_files.sh               # 文件整理脚本
```

### 新增/修改的代码
- `trainers/siglip_trainable.py` - 可训练版本（支持learnable/attention/transformer）
- `train_caption.py` - 添加了MODEL.LOCAL_AGGREGATION配置支持
- `configs/trainers/SigLIP/voc2007_trainable.yaml` - 可训练配置文件

### 实验结果
- `output/evaluation/siglip_aggregation_test/voc2007_distill/voc2007_*/log.txt`

---

## 📖 阅读顺序建议

### 如果你想快速了解结果
1. 📄 EXPERIMENT_SUMMARY.md（5分钟）
2. 📄 AGGREGATION_METHODS_EXPLAINED.md（10分钟）

### 如果你想深入理解
1. 📄 AGGREGATION_METHODS_EXPLAINED.md（数学原理）
2. 📄 SigLIP2_LOCAL_BRANCH_ANALYSIS.md（为什么这么低？）
3. 📄 AGGREGATION_RESULTS.md（下一步方案）

### 如果你想自己实验
1. 📄 EXPERIMENT_SUMMARY.md（了解现状）
2. 🔧 运行 `bash launch_eval.sh gap 0`（复现实验）
3. 🔧 运行 `bash scripts/train_siglip_local.sh learnable 0`（训练local）

---

## 🎓 方法对比（简化版）

### GAP (推荐) ⭐
```python
# 先平均特征，再计算logits
aggregated = mean(patches)
logits = aggregated @ text.T
```
- 简单、快速、有效
- 结果：82.18%

### MEAN (等价于GAP)
```python
# 先计算logits，再平均
logits_per_patch = patches @ text.T
logits = mean(logits_per_patch)
```
- 数学上等价于GAP
- 结果：82.18%

### MAX (次优)
```python
# 取最大值
logits_per_patch = patches @ text.T
logits = max(logits_per_patch)
```
- 丢失信息，效果较差
- 结果：78.21%

### OLD (有bug) ❌
```python
# 错误的softmax
logits_per_patch = patches @ text.T
weights = softmax(logits_per_patch, dim=1)  # ❌ 错误！
logits = sum(logits_per_patch * weights)
```
- Bug导致预测拉平
- 结果：76.95%

---

## 💡 关键问题解答

### Q1: 为什么GAP和MEAN结果完全一样？
**A**: 线性运算满足交换律。`mean(A @ B) = mean(A) @ B`。数学上完全等价。

### Q2: 为什么OLD方法有bug？
**A**: softmax在错误的维度（patch维度）归一化，导致每个类别独立计算权重，失去了类别间的竞争关系。

### Q3: 为什么local分支性能这么低（7.83%）？
**A**: SigLIP2的patch tokens在预训练时只用于辅助全局分类，没有针对局部语义的监督信号。需要训练才能提升。

### Q4: 下一步该做什么？
**A**: 训练local分支！使用 `train_siglip_local.sh` 脚本，预期提升到85-90%。

### Q5: GAP和MEAN哪个更好？
**A**: 完全一样！推荐GAP因为更符合直觉（先聚合特征）。

---

## 🔗 相关链接

- [原始TODO](TODO_SIGLIP_FIX.md) - Bug发现过程
- [实验配置](configs/trainers/SigLIP/) - 所有配置文件
- [Trainer代码](trainers/siglip_trainable.py) - 可训练版本
- [实验脚本](scripts/) - 所有脚本文件

---

## 📞 需要帮助？

### 查看实验进度
```bash
watch -n 10 'bash watch_results.sh'
```

### 检查GPU使用
```bash
nvidia-smi
```

### 停止所有实验
```bash
pkill -f train_caption.py
```

### 重新开始
```bash
# 1. 停止进程
pkill -9 -f train_caption.py

# 2. 清理输出
rm -rf output/evaluation/siglip_aggregation_test/

# 3. 重新运行
bash launch_eval.sh gap 0
```

---

**最后更新**: 2026-02-04  
**状态**: ✅ 所有评估实验完成  
**下一步**: 训练local分支（预期2-4小时）

---

## 🧹 文件管理

### 整理文件
如果文件又变多了，运行：
```bash
bash cleanup_files.sh
```

这会：
- 归档旧的实验日志到 `logs_archive/old_logs/`
- 整理当前日志到 `logs/eval_logs/`
- 保留重要历史日志到 `logs/history/`
- 删除临时和重复文件

### 查看实验日志
```bash
# 当前实验日志
ls -lh logs/eval_logs/

# 历史重要日志
ls -lh logs/history/

# 旧的失败日志
ls -lh logs_archive/old_logs/
```

