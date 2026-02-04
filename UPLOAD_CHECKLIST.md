# 📋 文件上传检查清单

## 🚨 关键发现

**大文件警告**：
- `output/` 目录: **235GB** ❌ 绝对不能上传！
- `output_0/` 目录: **44GB** ❌ 不能上传！
- `logs/` + `logs_archive/`: **180KB** ✅ 可以上传但建议忽略

---

## ✅ 推荐上传的文件（按优先级）

### 🔴 最高优先级（核心成果）

#### 1. 分析文档（13个.md文件，~70KB）
```bash
AGGREGATION_METHODS_EXPLAINED.md          # 6.8K  ⭐⭐⭐⭐⭐
AGGREGATION_RESULTS.md                      # 2.2K  ⭐⭐⭐⭐⭐
LOCAL_BRANCH_WEAKNESS_ANALYSIS.md          # 9.6K  ⭐⭐⭐⭐⭐
EXPERIMENT_SUMMARY.md                      # 6.4K  ⭐⭐⭐⭐⭐
README_EXPERIMENTS.md                      # 6.5K  ⭐⭐⭐⭐⭐
SigLIP2_LOCAL_BRANCH_ANALYSIS.md          # 6.6K  ⭐⭐⭐⭐
SigLIP2_ANALYSIS_REPORT.md                 # 6.4K  ⭐⭐⭐
TODO_SIGLIP_FIX.md                         # 5.0K  ⭐⭐⭐
PROJECT_STATUS.md                          # 3.7K  ⭐⭐⭐
experiments_completed_summary.txt          # 3.5K  ⭐⭐⭐⭐
RESTART_RECOVERY.md                        # 4.5K  ⭐⭐
README.md                                  # 7.9K  ⭐⭐
疑问.md                                    # 321B  ⭐
```

**命令**：
```bash
git add *.md experiments_completed_summary.txt
```

#### 2. 核心代码文件（3个修改的文件）
```bash
train_caption.py              # 修改：添加MODEL.LOCAL_AGGREGATION等配置
trainers/siglip.py           # 原始实现（保留）
trainers/siglip_trainable.py # 新增：可训练版本
```

**命令**：
```bash
git add train_caption.py
git add trainers/siglip.py
git add trainers/siglip_trainable.py
```

#### 3. 配置文件（SigLIP相关）
```bash
configs/trainers/SigLIP/voc2007.yaml                 # 原始配置
configs/trainers/SigLIP/voc2007_trainable.yaml        # 可训练配置
configs/trainers/SigLIP/voc2007_gap.yaml              # GAP配置
configs/trainers/SigLIP/voc2007_mean.yaml             # MEAN配置
configs/trainers/SigLIP/voc2007_max.yaml              # MAX配置
configs/trainers/SigLIP/voc2007_old.yaml              # OLD配置
```

**命令**：
```bash
git add configs/trainers/SigLIP/*.yaml
```

### 🟡 中等优先级（辅助工具）

#### 4. 有用的脚本
```bash
launch_eval.sh                # 快速评估脚本
watch_results.sh              # 监控脚本
cleanup_files.sh              # 文件整理脚本
watch_training.sh             # 训练监控脚本
```

**命令**：
```bash
git add launch_eval.sh watch_results.sh cleanup_files.sh watch_training.sh
```

#### 5. 实验配置（datasets配置）
```bash
configs/datasets/voc2007_distill.yaml
configs/datasets/voc2007.yaml
```

---

## ❌ 绝对不要上传的文件

### 🚨 超大文件（会耗尽仓库空间）

```
output/              235GB  ❌❌❌
output_0/            44GB   ❌❌❌
logs/eval_logs/      ~100MB ⚠️️ (可重新生成)
logs_archive/old_logs/ ~100KB ⚠️️
```

### 📝 临时日志文件

```
eval_*.log           # 评估日志
log_*.txt           # 失败尝试的日志
output_*.log        # 输出日志
*.log               # 所有日志文件
```

### 🔧 临时和测试文件

```
quick_test_aggregations.py
test_siglip_fix.py
analyze_local_aggregation.py
debug_siglip_local.py
aggregation_comparison.png  # 图片文件
```

### 📦 大型依赖库

```
Dassl.pytorch-master/   # 应该用submodule或requirements管理
```

---

## 🎯 推荐的上传命令

### 方案1：只上传核心成果（推荐）⭐

```bash
# 1. 确保.gitignore已配置
cat .gitignore  # 检查是否包含output/和logs/

# 2. 添加核心文档
git add *.md experiments_completed_summary.txt

# 3. 添加核心代码
git add train_caption.py
git add trainers/siglip.py
git add trainers/siglip_trainable.py

# 4. 添加配置文件
git add configs/trainers/SigLIP/*.yaml

# 5. 添加有用脚本
git add launch_eval.sh watch_results.sh cleanup_files.sh

# 6. 提交
git commit -m "exp: SigLIP2 local branch evaluation and bug fix

## 核心成果
- Evaluated 4 aggregation methods: GAP (82.18%), MEAN (82.18%), MAX (78.21%), OLD (76.95%)
- Fixed softmax bug in original implementation (+5.23% improvement)
- GAP and MEAN are mathematically equivalent (verified experimentally)

## 新增内容
- SigLIP2_Trainable: trainable local branch version
- Comprehensive analysis documentation (13 files)
- Experiment scripts and monitoring tools

## 关键发现
- Local branch weakness is due to SigLIP2's image-level training objective
- Patch tokens lack semantic supervision (only 7.83% mAP vs 83.86% global)
- Training local branch required for improvement

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

### 方案2：添加更多实验配置（可选）

```bash
# 额外添加数据集配置
git add configs/datasets/voc2007*.yaml

# 额外添加所有脚本
git add scripts/*.sh
git add train_local_parallel.sh watch_training.sh
```

---

## ⚠️ 上传前必做检查

### 1. 检查.gitignore是否正确

```bash
cat .gitignore | grep -E "^output/|^logs/"
```

应该看到：
```
output/
logs/
```

### 2. 检查暂存区大小

```bash
# 查看将要上传的文件大小
git status
git diff --cached --stat
```

### 3. 检查是否误选了大文件

```bash
# 查找大于10MB的文件
find . -type f -size +10M -not -path "./.git/*" -not -path "./Dassl.pytorch-master/*"
```

如果看到output/或logs/，检查.gitignore！

---

## 📊 文件统计

| 类别 | 数量 | 大小 | 建议 |
|------|------|------|------|
| **Markdown文档** | 13 | ~70KB | ✅ 全部上传 |
| **核心代码** | 3 | ~50KB | ✅ 全部上传 |
| **配置文件** | 7 SigLIP + 2 datasets | ~20KB | ✅ 全部上传 |
| **脚本** | 5 | ~10KB | ✅ 全部上传 |
| **输出目录** | - | 235GB | ❌ 不要上传 |
| **日志文件** | ~30 | ~100MB | ⚠️ 建议忽略 |
| **测试文件** | 5 | ~20KB | ⚠️ 可选 |

---

## 🚀 快速上传流程（3步）

```bash
# 步骤1: 清理
bash cleanup_files.sh

# 步骤2: 添加文件
git add *.md experiments_completed_summary.txt
git add train_caption.py trainers/siglip*.py
git add configs/trainers/SigLIP/*.yaml
git add launch_eval.sh watch_results.sh cleanup_files.sh

# 步骤3: 提交
git commit -m "exp: SigLIP2 evaluation and analysis

See README_EXPERIMENTS.md for details.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"

git push
```

---

## ✅ 最终确认

提交前请确认：

- [x] .gitignore已创建（已包含output/和logs/）
- [ ] 所有.md文档已添加
- [ ] 核心代码已添加
- [ ] 配置文件已添加
- [ ] 没有添加output/目录
- [ ] 没有添加logs/目录
- [ ] 没有添加临时日志文件
- [ ] 提交信息清晰明确

---

**最后检查命令**：
```bash
# 查看将要提交的文件
git status

# 查看文件大小（应该很小，<1MB）
du -sh $(git diff --cached --name-only) 2>/dev/null
```

