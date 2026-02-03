"""
测试 SigLIP 2 local 分支修复效果
"""
import torch
import torch.nn.functional as F
from clip import clip

device = "cpu"
model, _ = clip.load("ViT-B/32", device=device)
visual = model.visual

# 测试数据
B, C, H, W = 2, 3, 224, 224
image = torch.randn(B, C, H, W).to(device)
num_classes = 5
text_features = F.normalize(torch.randn(num_classes, 512).to(device), dim=-1)
logit_scale = model.logit_scale.exp()

# 模拟 ZSCLIP dense 实现
x = image.type(visual.conv1.weight.dtype)
x = visual.conv1(x)
x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)
cls = visual.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
x = torch.cat([cls, x], dim=1)
x = x + visual.positional_embedding.to(x.dtype)
x = visual.ln_pre(x)
x = x.permute(1,0,2)
x = visual.transformer(x)
x = x.permute(1,0,2)  # [B, 1+HW, 768]

tokens_ln = visual.ln_post(x)
patches_all = tokens_ln @ visual.proj  # [B, 1+HW, 512]
patches_all_norm = F.normalize(patches_all, dim=-1)

print("=" * 60)
print("对比修复前后的 SigLIP 2 Local 分支")
print("=" * 60)

# ========== 错误方式（当前 SigLIP 2）：包含 CLS ==========
logits_wrong = logit_scale * torch.einsum("bnm,cm->bnc", patches_all_norm, text_features)  # [B, 1+HW, C]
w_wrong = torch.softmax(logits_wrong, dim=1)
logits_local_wrong = torch.sum(logits_wrong * w_wrong, dim=1)

print("\n[错误] 当前 SigLIP 2 方式 (包含 CLS):")
print(f"  patches shape: {patches_all_norm.shape} (包含 CLS)")
print(f"  logits_tok shape: {logits_wrong.shape}")
print(f"  local logits: {logits_local_wrong}")

# ========== 正确方式：排除 CLS ==========
patches_only = patches_all_norm[:, 1:, :]  # [B, HW, 512] - 排除 CLS
logits_correct = logit_scale * torch.einsum("bnm,cm->bnc", patches_only, text_features)  # [B, HW, C]
w_correct = torch.softmax(logits_correct, dim=1)
logits_local_correct = torch.sum(logits_correct * w_correct, dim=1)

print("\n[正确] 修复后方式 (排除 CLS):")
print(f"  patches shape: {patches_only.shape} (排除 CLS)")
print(f"  logits_tok shape: {logits_correct.shape}")
print(f"  local logits: {logits_local_correct}")

# ========== 全局分支 (CLS only) ==========
cls_token = patches_all_norm[:, 0, :]  # [B, 512]
logits_global = logit_scale * (cls_token @ text_features.t())

print("\n[全局分支] CLS token:")
print(f"  cls_token shape: {cls_token.shape}")
print(f"  global logits: {logits_global}")

# ========== 分析差异 ==========
print("\n" + "=" * 60)
print("差异分析")
print("=" * 60)

diff = torch.abs(logits_local_wrong - logits_local_correct).mean().item()
print(f"Local logits 差异 (mean abs): {diff:.4f}")

print(f"\n错误方式 - CLS token 参与了局部注意力，导致:")
print(f"  1. CLS 的全局语义污染了局部特征")
print(f"  2. softmax 权重分配偏向 CLS")
print(f"  3. 局部特征被稀释")

# 检查 softmax 权重分布
print(f"\nsoftmax 权重分析:")
print(f"  错误方式权重分布: CLS={w_wrong[0,:,0].tolist()[:3]}... (前3个)")
print(f"  正确方式权重分布: patch={w_correct[0,:,0].tolist()[:3]}... (前3个)")

# CLS token 在错误方式中的权重
cls_weight_mean = w_wrong[:, 0, :].mean().item()
print(f"  CLS token 平均权重: {cls_weight_mean:.4f}")
print(f"  → 说明 CLS token 对 local logits 贡献了 {cls_weight_mean*100:.1f}%")

print("\n" + "=" * 60)
print("修复方案")
print("=" * 60)
print("在 trainers/siglip.py 的 SigLIP2LocalGlobal.forward() 中:")
print("")
print("  # 修改前 (第 117-121 行):")
print("  patches = self._project_tokens(tokens)              # [B,1+N,D]")
print("  logits_tok = (patches @ self.text_features.t()) * scale + bias")
print("  w = torch.softmax(logits_tok, dim=1)")
print("  logits_local = torch.sum(logits_tok * w, dim=1)")
print("")
print("  # 修改后:")
print("  patches = self._project_tokens(tokens)              # [B,1+N,D]")
print("  patches_only = patches[:, 1:, :]                    # [B,N,D] 排除 CLS")
print("  logits_tok = (patches_only @ self.text_features.t()) * scale + bias")
print("  w = torch.softmax(logits_tok, dim=1)")
print("  logits_local = torch.sum(logits_tok * w, dim=1)")