#!/usr/bin/env python3
"""
快速测试不同的聚合方法，不需要完整运行评估
"""

import sys
sys.path.insert(0, '/home/czh/mnt/TaI-DPT/Dassl.pytorch-master')
sys.path.insert(0, '/home/czh/mnt/TaI-DPT')

import torch
import torch.nn.functional as F
import numpy as np
from open_clip import create_model_from_pretrained, get_tokenizer

print("=" * 80)
print("快速验证：不同聚合方法的对比测试")
print("=" * 80)

# 加载模型
print("\n1. 加载SigLIP2模型...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess, tokenizer, used_id = create_model_from_pretrained(
    "hf-hub:timm/ViT-SO400M-16-SigLIP2-256"
)
model = model.to(device).eval()
print(f"✅ 模型加载成功: {used_id}")

# 准备text features (VOC2007的20个类别)
print("\n2. 准备text features...")
voc_classes = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
prompts = [f"a photo of a {c}." for c in voc_classes]
text = tokenizer(prompts).to(device)
with torch.no_grad():
    text_features = model.encode_text(text, normalize=True)
print(f"✅ Text features shape: {text_features.shape}")

# 提取模型组件
trunk = model.visual.trunk
vit_ln_post = getattr(trunk, "norm", None)
vit_proj = model.visual.head
has_bias = hasattr(model, "logit_bias")
scale = model.logit_scale.exp() if hasattr(model, "logit_scale") else 1.0
bias = model.logit_bias if has_bias else 0.0

print(f"✅ Model components extracted")
print(f"   - logit_scale: {scale.item():.4f}")
print(f"   - logit_bias: {bias:.4f}")

# 创建一个假图像batch进行测试
print("\n3. 创建测试图像batch...")
batch_size = 4
test_image = torch.randn(batch_size, 3, 256, 256).to(device)
print(f"✅ Test image shape: {test_image.shape}")

def encode_patches(image):
    """提取patch tokens"""
    x = trunk.patch_embed(image)

    # add cls
    if hasattr(trunk, "cls_token") and trunk.cls_token is not None:
        cls = trunk.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)

    # pos embed
    if hasattr(trunk, "_pos_embed"):
        x = trunk._pos_embed(x)
    elif hasattr(trunk, "pos_embed") and trunk.pos_embed is not None:
        x = x + trunk.pos_embed

    # blocks
    for blk in trunk.blocks:
        x = blk(x)

    # norm
    if vit_ln_post is not None:
        x = vit_ln_post(x)

    return x

def test_aggregation_method(name, patches_only, text_features, scale, bias):
    """测试一个聚合方法"""
    if name == "old (buggy)":
        # 原始的有bug的方法
        logits_tok = (patches_only @ text_features.t()) * scale + bias
        w = torch.softmax(logits_tok, dim=1)
        logits_local = torch.sum(logits_tok * w, dim=1)
    elif name == "gap":
        # GAP-style：先聚合特征，再计算logits
        patches_aggregated = torch.mean(patches_only, dim=1)
        logits_local = (patches_aggregated @ text_features.t()) * scale + bias
    elif name == "mean":
        # logits层面平均
        logits_tok = (patches_only @ text_features.t()) * scale + bias
        logits_local = torch.mean(logits_tok, dim=1)
    elif name == "max":
        # logits层面最大值
        logits_tok = (patches_only @ text_features.t()) * scale + bias
        logits_local = torch.max(logits_tok, dim=1)[0]
    else:
        raise ValueError(f"Unknown method: {name}")

    return logits_local

# 提取patches
print("\n4. 提取patch tokens...")
with torch.no_grad():
    tokens = encode_patches(test_image)  # [B, 1+N, Cv]
    patches = vit_proj(tokens)  # [B, 1+N, D]
    patches = F.normalize(patches, dim=-1)
    patches_only = patches[:, 1:, :]  # [B, N, D] 排除CLS

print(f"✅ Tokens shape: {tokens.shape}")
print(f"✅ Patches shape: {patches.shape}")
print(f"✅ Patches only shape: {patches_only.shape}")

# 测试不同聚合方法
print("\n5. 测试不同聚合方法...")
print("=" * 80)

methods = ["old (buggy)", "gap", "mean", "max"]
results = {}

for method in methods:
    with torch.no_grad():
        logits_local = test_aggregation_method(method, patches_only, text_features, scale, bias)

    results[method] = logits_local

    # 分析统计信息
    logits_np = logits_local.cpu().numpy()
    mean_val = logits_np.mean()
    std_val = logits_np.std()
    min_val = logits_np.min()
    max_val = logits_np.max()

    print(f"\n方法: {method}")
    print(f"  Logits shape: {logits_local.shape}")
    print(f"  Mean: {mean_val:.4f}")
    print(f"  Std: {std_val:.4f}")
    print(f"  Min: {min_val:.4f}")
    print(f"  Max: {max_val:.4f}")
    print(f"  Range: {max_val - min_val:.4f}")

# 对比分析
print("\n" + "=" * 80)
print("对比分析")
print("=" * 80)

# 计算logits的方差（越大表示类别区分度越高）
for method, logits in results.items():
    logits_np = logits.cpu().numpy()
    # 计算跨类别的方差（每个样本的平均类别方差）
    per_sample_var = np.var(logits_np, axis=1).mean()
    print(f"{method:15s} - 类别方差: {per_sample_var:.4f}")

print("\n" + "=" * 80)
print("预期结果：")
print("  - old (buggy): 方差很小（不同类别被拉平）")
print("  - gap/mean/max: 方差较大（保留类别区分度）")
print("=" * 80)

# 可视化对比（对于第一个样本）
print("\n6. 生成可视化对比...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('不同聚合方法的Logits对比 (样本0)', fontsize=16)

axes = axes.flatten()
for i, method in enumerate(methods):
    ax = axes[i]
    logits_sample = results[method][0].cpu().numpy()

    ax.bar(range(len(voc_classes)), logits_sample)
    ax.set_title(f'{method}')
    ax.set_xlabel('类别')
    ax.set_ylabel('Logit值')
    ax.set_xticks(range(0, len(voc_classes), 2))
    ax.set_xticklabels([voc_classes[j] for j in range(0, len(voc_classes), 2)], rotation=45, ha='right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/czh/mnt/TaI-DPT/aggregation_comparison.png', dpi=150, bbox_inches='tight')
print("✅ 可视化结果已保存到: aggregation_comparison.png")

print("\n" + "=" * 80)
print("测试完成！")
print("=" * 80)
