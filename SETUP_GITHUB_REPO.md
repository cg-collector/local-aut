# 🚀 创建GitHub仓库并上传代码指南

## 步骤1：在GitHub上创建新仓库

### 1.1 访问GitHub

打开浏览器，访问：`https://github.com`

### 1.2 创建新仓库

1. 点击右上角的 **+** 号
2. 选择 **New repository**
3. 填写仓库信息：
   - **Repository name**: `TaI-DPT-SigLIP2` (或你喜欢的名字)
   - **Description**: `SigLIP2 local branch evaluation and analysis`
   - **Visibility**: 
     - ✅ **Public**（公开，所有人可见） - 推荐
     - ⚪ **Private**（私有，只有你能看到）
   - ⚪ **不要勾选** "Add a README file"
   - ⚪ **不要勾选** "Add .gitignore"
   - ⚪ **不要勾选** "Choose a license"

4. 点击 **Create repository**

### 1.3 获取仓库地址

创建后，GitHub会显示你的仓库地址，格式如下：

```
https://github.com/你的用户名/TaI-DPT-SigLIP2.git
```

**记住这个地址！** 后面会用到。

---

## 步骤2：配置本地Git仓库

### 2.1 查看当前远程仓库

```bash
git remote -v
```

当前显示：
```
origin	git@github.com:guozix/TaI-DPT.git (fetch)
origin	git@github.com:guozix/TaI-DPT.git (push)
```

### 2.2 移除旧的远程仓库

```bash
git remote remove origin
```

### 2.3 添加你自己的远程仓库

**替换为你的仓库地址：**

```bash
# 方式1：HTTPS（推荐，简单）
git remote add origin https://github.com/你的用户名/TaI-DPT-SigLIP2.git

# 方式2：SSH（需要配置SSH密钥）
git remote add origin git@github.com:你的用户名/TaI-DPT-SigLIP2.git
```

**示例（假设你的用户名是`yourname`）：**

```bash
git remote add origin https://github.com/yourname/TaI-DPT-SigLIP2.git
```

### 2.4 验证配置

```bash
git remote -v
```

应该显示：
```
origin	https://github.com/你的用户名/TaI-DPT-SigLIP2.git (fetch)
origin	https://github.com/你的用户名/TaI-DPT-SigLIP2.git (push)
```

---

## 步骤3：添加文件到Git

### 3.1 运行添加脚本

```bash
bash add_to_git.sh
```

### 3.2 手动添加（可选，如果脚本失败）

```bash
# 添加文档
git add *.md experiments_completed_summary.txt

# 添加代码
git add train_caption.py trainers/siglip.py trainers/siglip_trainable.py

# 添加配置
git add configs/trainers/SigLIP/*.yaml

# 添加脚本
git add launch_eval.sh watch_results.sh cleanup_files.sh watch_training.sh
```

---

## 步骤4：提交更改

```bash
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

See README_EXPERIMENTS.md for details.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## 步骤5：推送到GitHub

### 5.1 首次推送（设置上游分支）

```bash
git push -u origin master
```

**如果使用HTTPS**，GitHub会要求你登录：
- 用户名：你的GitHub用户名
- 密码：你的GitHub密码或Personal Access Token

**如果使用SSH**，需要先配置SSH密钥。

### 5.2 后续推送

```bash
git push
```

---

## 🔑 GitHub认证（如果使用HTTPS）

### 方式1：密码（已不推荐，可能不支持）

直接输入GitHub用户名和密码。

### 方式2：Personal Access Token（推荐）⭐

1. 生成Token：
   - GitHub → Settings
   - Developer settings
   - Personal access tokens
   - Tokens (classic)
   - Generate new token
   - 勾选 `repo` 权限
   - Generate token

2. 使用Token：
   - 用户名：你的GitHub用户名
   - 密码：生成的token（而不是你的GitHub密码）

---

## 📊 完整流程示例

假设你的GitHub用户名是`zhangsan`：

```bash
# 1. 创建GitHub仓库（在浏览器操作）
#    仓库名：TaI-DPT-SigLIP2
#    地址：https://github.com/zhangsan/TaI-DPT-SigLIP2

# 2. 配置远程仓库
git remote remove origin
git remote add origin https://github.com/zhangsan/TaI-DPT-SigLIP2.git

# 3. 添加文件
bash add_to_git.sh

# 4. 提交
git commit -m "exp: SigLIP2 evaluation and analysis

- Evaluated 4 aggregation methods
- Fixed softmax bug (+5.23% improvement)
- Added trainable local branch version
- 13 analysis documents

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"

# 5. 推送
git push -u origin master
```

---

## ✅ 成功标志

推送成功后，你应该看到：

```
Enumerating objects: 50, done.
Counting objects: 100% (50/50), done.
Delta compression using up to 8 threads
Compressing objects: 100% (30/30), done.
Writing objects: 100% (30/30), 16.00 KiB | 3.2 MiB/s, done.
Total 30 (delta 10), reused 0 (delta 0), pack-reused 0
remote: Resolving deltas: 100% (10/10), done.
To https://github.com/你的用户名/TaI-DPT-SigLIP2.git
 * [new branch]      master -> master
```

---

## 🔗 访问你的仓库

推送成功后，访问：

```
https://github.com/你的用户名/TaI-DPT-SigLIP2
```

你应该能看到：
- 所有.md文档
- 代码文件
- 配置文件
- 脚本文件

---

## 📱 在其他设备上克隆

在其他设备上：

```bash
git clone https://github.com/你的用户名/TaI-DPT-SigLIP2.git
cd TaI-DPT-SigLIP2

# 查看文档
cat README_EXPERIMENTS.md
```

---

## ⚠️ 常见问题

### Q1: 推送失败，显示"Authentication failed"

**A**: 使用Personal Access Token而不是密码：
1. 生成Token：GitHub → Settings → Developer settings → Personal access tokens
2. 勾选`repo`权限
3. 用Token代替密码

### Q2: 推送失败，显示"Repository not found"

**A**: 检查：
1. 仓库名字是否正确
2. 是否有访问权限（如果是私有仓库）
3. Token是否有`repo`权限

### Q3: 文件太大，推送失败

**A**: 检查是否误选了大文件：
```bash
git reset
bash add_to_git.sh  # 重新添加（会过滤大文件）
git commit
git push
```

---

## 🎯 下一步

1. **现在**：按照步骤1创建GitHub仓库
2. **然后**：回到这里，告诉我你的仓库地址
3. **最后**：我会帮你配置并推送代码

准备好了吗？创建完GitHub仓库后告诉我！🚀
