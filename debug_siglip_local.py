"""
调试脚本：对比 ZSCLIP dense 和 SigLIP 2 的 local 分支实现
找出为什么 SigLIP 2 的 local 分支效果不好
"""
import torch
import torch.nn.functional as F
from clip import clip

print("=" * 60)
print("分析 CLIP ViT Dense Local 实现的细节")
print("=" * 60)

# 加载 CLIP 模型
device = "cpu"
model, _ = clip.load("ViT-B/32", device=device)
visual = model.visual

print("\n1. CLIP ViT-B/32 结构:")
print(f"   - ln_post: {visual.ln_post}")
print(f"   - proj: {visual.proj.shape}")

# 创建测试图像
B, C, H, W = 2, 3, 224, 224
image = torch.randn(B, C, H, W).to(device)

print(f"\n2. 测试图像: {image.shape}")

# ========== ZSCLIP Dense 实现 ==========
print("\n3. ZSCLIP Dense 实现 (有效的):")
x = image.type(visual.conv1.weight.dtype)
x = visual.conv1(x)                                     # [B, C, H, W]
x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)  # [B, HW, C]
print(f"   patch_embed: {x.shape}")

cls = visual.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
x = torch.cat([cls, x], dim=1)                          # [B, 1+HW, C]
print(f"   + cls_token: {x.shape}")

x = x + visual.positional_embedding.to(x.dtype)
x = visual.ln_pre(x)
x = x.permute(1,0,2)
x = visual.transformer(x)
x = x.permute(1,0,2)                                    # [B, 1+HW, 768]
print(f"   after transformer: {x.shape}")

# 关键点：ln_post 和 proj
tokens_ln = visual.ln_post(x)                          # [B, 1+HW, 768]
print(f"   after ln_post: {tokens_ln.shape}")

patches = tokens_ln @ visual.proj                       # [B, 1+HW, 512]
print(f"   after proj: {patches.shape}")

patches_norm = F.normalize(patches, dim=-1)
print(f"   after normalize: {patches_norm.shape}")

# 关键：排除 CLS token (从 index 1 开始)
patches_only = patches_norm[:, 1:, :]                   # [B, HW, 512]
print(f"   patches only (no CLS): {patches_only.shape}")

# ========== 分析差异点 ==========
print("\n4. 关键差异点分析:")
print(f"   - tokens 包含 CLS: {x.shape[1]} 个 (1 CLS + {x.shape[1]-1} patches)")
print(f"   - local 分支应该只用 patches，不用 CLS!")
print(f"   - CLS token 代表全局语义，patches 代表局部语义")

# ========== 检查 SigLIP 2 实现的问题 ==========
print("\n5. SigLIP 2 实现潜在问题:")
print("   问题1: 可能没有排除 CLS token")
print("   问题2: vit_proj 可能不是等效的投影")
print("   问题3: logit_scale 和 logit_bias 的使用方式不同")

# ========== 创建对比示例 ==========
print("\n6. 模拟多标签场景:")
num_classes = 5
text_features = F.normalize(torch.randn(num_classes, 512).to(device), dim=-1)
logit_scale = model.logit_scale.exp()

# ZSCLIP 方式：只用 patches
logits_patches_only = logit_scale * torch.einsum("bnm,cm->bnc",
                                                  patches_only, text_features)
w = torch.softmax(logits_patches_only, dim=1)
logits_local_zsclip = torch.sum(logits_patches_only * w, dim=1)

# 错误方式：包含 CLS
logits_with_cls = logit_scale * torch.einsum("bnm,cm->bnc",
                                              patches_norm, text_features)
w_cls = torch.softmax(logits_with_cls, dim=1)
logits_local_wrong = torch.sum(logits_with_cls * w_cls, dim=1)

print(f"   ZSCLIP local logits (patches only): {logits_local_zsclip.shape}")
print(f"   错误方式 local logits (with CLS): {logits_local_wrong.shape}")
print(f"   差异: {torch.abs(logits_local_zsclip - logits_local_wrong).mean().item():.4f}")

# 全局分支 (CLS token)
cls_token = tokens_ln[:, 0, :] @ visual.proj
cls_token = F.normalize(cls_token, dim=-1)
logits_global = logit_scale * (cls_token @ text_features.t())

print(f"\n   Global logits (CLS): {logits_global.shape}")
print(f"   Local logits (patches): {logits_local_zsclip.shape}")

print("\n7. 结论:")
print("   ✓ local 分支应该排除 CLS token，只用 patches")
print("   ✓ CLS token 用于 global 分支")
print("   ✓ patches 用于 local 分支 (空间注意力聚合)")

# ========== SigLIP 2 特有问题 ==========
print("\n8. SigLIP 2 需要检查的点:")
print("   [ ] _encode_image_tokens_timm_vit 返回的 tokens 是否包含 CLS?")
print("   [ ] _project_tokens 是否正确处理 timm 的 head?")
print("   [ ] local 分支是否应该从 tokens[:, 1:, :] 开始 (去掉 CLS)?")
print("   [ ] softmax 注意力是否正确应用在 patch 维度?")