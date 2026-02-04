import os
import os.path as osp
import warnings
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dassl.engine import TRAINER_REGISTRY, TrainerX



import torch
import torch.nn as nn
import torch.nn.functional as F

class SigLIP2LocalGlobal(nn.Module):
    """
    针对 open_clip.create_model_from_pretrained('hf-hub:timm/ViT-*-SigLIP2-*')
    - global: model.encode_image(image, normalize=True)
    - local:  取 timm ViT tokens (CLS+patch) -> project -> 聚合

    支持多种聚合方法：
    - 'old': 原始方法（有bug，仅用于对比）
    - 'gap': GAP-style（推荐，先聚合特征再计算logits）
    - 'mean': logits层面平均
    - 'max': logits层面最大值
    - 'learnable': 可学习的聚合权重
    - 'attention': 注意力机制聚合
    """

    def __init__(self, openclip_model, text_features: torch.Tensor, aggregation='gap',
                 num_patches=256, trainable=False, embed_dim=1152):
        """
        openclip_model: open_clip 模型（create_model_from_pretrained 返回的 model）
        text_features:  [C, D]，已 normalize（建议用 model.encode_text(..., normalize=True) 得到）
        aggregation: 聚合方法，'gap'/'mean'/'max'/'old'/'learnable'/'attention'
        num_patches: patch数量（用于可学习聚合）
        trainable: 是否启用可训练的local分支
        """
        super().__init__()
        self.model = openclip_model
        self.register_buffer("text_features", text_features, persistent=True)
        self.aggregation = aggregation
        self.embed_dim = embed_dim

        # logit_scale / logit_bias（SigLIP2 常有 bias）
        self.has_bias = hasattr(self.model, "logit_bias")
        self.is_vit = True  # timm siglip2 都是 vit 系列

        # 视觉 trunk（timm ViT）
        self.trunk = self.model.visual.trunk  # timm VisionTransformer

        # token 后处理“等价于 CLIP 的 ln_post + proj”
        # timm ViT：最后通常有 trunk.norm（LayerNorm）
        self.vit_ln_post = getattr(self.trunk, "norm", None)

        # open_clip.timm_model.TimmModel 这条路：投影一般在 visual.head
        self.vit_proj = getattr(self.model.visual, "head", None)
        if self.vit_proj is None:
            raise RuntimeError(
                "找不到 visual.head（TimmModel 的投影头）。请打印 dir(model.visual) 确认字段名。"
            )

        # 可选：打印一下确认 head 是什么
        print("visual.head =", self.vit_proj)

        # ===== 可训练的local分支组件 =====
        self.trainable = trainable

        if aggregation == 'learnable':
            # 可学习的patch权重
            self.patch_weights = nn.Parameter(torch.ones(num_patches) / num_patches)
            print(f"✅ 可学习聚合权重初始化: {num_patches} patches")

        elif aggregation == 'attention':
            # 注意力聚合
            self.attention_query = nn.Parameter(torch.randn(1, 1, embed_dim))
            self.attention = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)
            self.local_proj = nn.Linear(embed_dim, embed_dim)
            print(f"✅ 注意力聚合初始化: embed_dim={embed_dim}, heads=8")

        elif aggregation == 'transformer':
            # Transformer encoder聚合
            encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.local_proj = nn.Linear(embed_dim, embed_dim)
            print(f"✅ Transformer聚合初始化: embed_dim={embed_dim}, layers=2")

        # 冻结预训练模型参数（如果需要可训练local分支）
        if trainable:
            for param in self.model.parameters():
                param.requires_grad = False
            print("✅ 预训练模型已冻结，只训练local分支组件")


    def _scale_bias(self):
        scale = self.model.logit_scale.exp() if hasattr(self.model, "logit_scale") else 1.0
        bias = self.model.logit_bias if self.has_bias else 0.0
        return scale, bias

    @torch.no_grad()
    def _encode_image_global(self, image):
        # open_clip 自带 normalize=True
        return self.model.encode_image(image, normalize=True)

    @torch.no_grad()
    def _encode_image_tokens_timm_vit(self, image):
        """
        稳定返回 tokens: [B, 1+N, Cv]
        """
        trunk = self.trunk

        # patch_embed: [B, N, Cv]
        x = trunk.patch_embed(image)

        # add cls
        if hasattr(trunk, "cls_token") and trunk.cls_token is not None:
            cls = trunk.cls_token.expand(x.shape[0], -1, -1)  # [B,1,Cv]
            x = torch.cat([cls, x], dim=1)                    # [B,1+N,Cv]

        # pos embed + drop
        if hasattr(trunk, "_pos_embed"):
            x = trunk._pos_embed(x)
        else:
            if hasattr(trunk, "pos_embed") and trunk.pos_embed is not None:
                x = x + trunk.pos_embed
            if hasattr(trunk, "pos_drop"):
                x = trunk.pos_drop(x)

        # blocks
        for blk in trunk.blocks:
            x = blk(x)

        # norm
        if self.vit_ln_post is not None:
            x = self.vit_ln_post(x)

        return x  # [B, 1+N, Cv]

    @torch.no_grad()
    def _project_tokens(self, tokens):
        # tokens: [B, 1+N, Cv]
        tok = self.vit_proj(tokens)  # Linear 通常支持 3D 输入
        tok = F.normalize(tok, dim=-1)
        return tok


    def forward(self, image):
        # ===== 全局分支 =====
        img_global = self._encode_image_global(image)  # [B, D]
        scale, bias = self._scale_bias()
        logits_global = (img_global @ self.text_features.t()) * scale + bias  # [B,C]

        # ===== 局部分支（patch token 聚合，排除 CLS）=====
        tokens = self._encode_image_tokens_timm_vit(image)  # [B, 1+N, Cv]
        patches = self._project_tokens(tokens)              # [B, 1+N, D]

        # 关键修复：local 分支只用 patches（排除 CLS token）
        # CLS token (index 0) 代表全局语义，已用于 global 分支
        # patches (index 1:) 代表局部语义，用于 local 分支
        patches_only = patches[:, 1:, :]                    # [B, N, D] 排除 CLS

        # ✨ 根据配置选择聚合方法
        if self.aggregation == 'gap':
            # 方法1: GAP-style（推荐）- 先在特征层聚合，再计算logits
            patches_aggregated = torch.mean(patches_only, dim=1)  # [B, D]
            logits_local = (patches_aggregated @ self.text_features.t()) * scale + bias  # [B, C]

        elif self.aggregation == 'mean':
            # 方法2: logits层面平均
            logits_tok = (patches_only @ self.text_features.t()) * scale + bias  # [B, N, C]
            logits_local = torch.mean(logits_tok, dim=1)  # [B, C]

        elif self.aggregation == 'max':
            # 方法3: logits层面最大值
            logits_tok = (patches_only @ self.text_features.t()) * scale + bias  # [B, N, C]
            logits_local = torch.max(logits_tok, dim=1)[0]  # [B, C]

        elif self.aggregation == 'old':
            # ❌ 原始方法（有bug，仅用于对比）
            logits_tok = (patches_only @ self.text_features.t()) * scale + bias  # [B, N, C]
            w = torch.softmax(logits_tok, dim=1)                            # [B, N, C]
            logits_local = torch.sum(logits_tok * w, dim=1)                 # [B, C]

        elif self.aggregation == 'learnable':
            # ✨ 方法4: 可学习的patch权重
            num_actual_patches = patches_only.size(1)
            weights = F.softmax(self.patch_weights[:num_actual_patches], dim=0)
            patches_aggregated = torch.sum(patches_only * weights.view(1, -1, 1), dim=1)  # [B, D]
            logits_local = (patches_aggregated @ self.text_features.t()) * scale + bias  # [B, C]

        elif self.aggregation == 'attention':
            # ✨ 方法5: 注意力机制聚合
            query = self.attention_query.expand(patches_only.size(0), -1, -1)  # [B, 1, D]
            aggregated, _ = self.attention(query, patches_only, patches_only)  # [B, 1, D]
            aggregated = self.local_proj(aggregated.squeeze(1))  # [B, D]
            aggregated = F.normalize(aggregated, dim=-1)
            logits_local = (aggregated @ self.text_features.t()) * scale + bias  # [B, C]

        elif self.aggregation == 'transformer':
            # ✨ 方法6: Transformer编码器聚合
            encoded = self.transformer_encoder(patches_only)  # [B, N, D]
            aggregated = torch.mean(encoded, dim=1)  # [B, D]
            aggregated = self.local_proj(aggregated)
            aggregated = F.normalize(aggregated, dim=-1)
            logits_local = (aggregated @ self.text_features.t()) * scale + bias  # [B, C]

        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")

        return logits_global, logits_local



# -----------------------------
# 0) Utils: parse NAME -> hf-hub:timm/...
# -----------------------------
def _infer_siglip2_hfhub_id(cfg_name: str, cfg) -> str:
    """
    支持几种写法：
      1) 直接写 hf-hub:timm/ViT-SO400M-16-SigLIP2-256
      2) 写 timm/ViT-SO400M-16-SigLIP2-256
      3) 写 demo 风格：So400m/16, B/16, L/16, B/32 (大小写不敏感)
         并从 cfg.INPUT.SIZE 推断分辨率（默认 256）
    """
    name = cfg_name.strip()

    if name.startswith("hf-hub:"):
        return name

    if name.startswith("timm/"):
        return "hf-hub:" + name

    # demo-style alias
    res = 256
    if hasattr(cfg, "INPUT") and hasattr(cfg.INPUT, "SIZE"):
        sz = cfg.INPUT.SIZE
        if isinstance(sz, (tuple, list)) and len(sz) == 2:
            res = int(sz[0])
        else:
            try:
                res = int(sz)
            except Exception:
                res = 256

    alias = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    alias = alias.replace("/", "")  # "so400m/16" -> "so400m16"

    # 常用：So400m/16
    if alias in ["so400m16", "so400m/16".replace("/", "")]:
        return f"hf-hub:timm/ViT-SO400M-16-SigLIP2-{res}"
    # 其他：B/16, L/16, B/32
    if alias in ["b16", "vitb16", "vitb/16".replace("/", "")]:
        return f"hf-hub:timm/ViT-B-16-SigLIP2-{res}"
    if alias in ["l16", "vitl16", "vitl/16".replace("/", "")]:
        return f"hf-hub:timm/ViT-L-16-SigLIP2-{res}"
    if alias in ["b32", "vitb32", "vitb/32".replace("/", "")]:
        return f"hf-hub:timm/ViT-B-32-SigLIP2-{res}"

    raise RuntimeError(
        f"无法解析 BACKBONE.NAME={cfg_name}\n"
        f"建议写成以下任意一种：\n"
        f"  - So400m/16\n"
        f"  - hf-hub:timm/ViT-SO400M-16-SigLIP2-256\n"
        f"  - timm/ViT-SO400M-16-SigLIP2-256\n"
    )


# -----------------------------
# 1) SigLIP2 loader (open_clip + timm HF hub)
# -----------------------------
def load_siglip2_to_device(cfg, device):
    """
    返回:
      model: open_clip 模型（含 encode_image / encode_text / logit_scale / logit_bias）
      preprocess: torchvision-like transform (PIL -> Tensor) 需要用在你的 dataloader
      tokenizer: open_clip tokenizer，用于 prompt tokenize
      used_id: hf-hub id 字符串
    """
    try:
        from open_clip import create_model_from_pretrained, get_tokenizer
    except Exception as e:
        raise RuntimeError(
            "缺少依赖 open_clip_torch 或 timm。\n"
            "请先执行：pip install -U open_clip_torch timm"
        ) from e

    name = cfg.MODEL.BACKBONE.NAME
    used_id = _infer_siglip2_hfhub_id(name, cfg)

    # 关键：按模型卡/示例的方式加载（避免 transformers Siglip2Model 的结构不匹配）
    model, preprocess = create_model_from_pretrained(used_id)
    tokenizer = get_tokenizer(used_id)

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    return model, preprocess, tokenizer, used_id


# -----------------------------
# 2) Wrapper：输出 (local, global)，兼容你 evaluator 的 test() 分支
# -----------------------------
class SigLIP2Wrapper(nn.Module):
    """
    train-free SigLIP2 + 固定模板 prompt
    - forward(image_tensor[B,3,H,W]) -> (logits_local[B,C], logits_global[B,C])

    说明：
    - open_clip 的 encode_image 默认给 pooled/global embedding；
      patch tokens 不一定在统一接口里暴露，因此这里先做 local=global（稳定跑通）。
    - 你后续若一定要 patch-token 的 local 聚合，需要根据 model.visual 的具体类型单独实现。
    """

    def __init__(self, cfg, classnames: List[str], model, preprocess, tokenizer, device):
        super().__init__()
        self.cfg = cfg
        self.classnames = classnames
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

        # 固定模板：你也可以按 dataset 用不同 template
        self.template = "a photo of a {}."

        with torch.no_grad():
            prompts = [self.template.format(c.replace("_", " ")) for c in classnames]
            # open_clip tokenizer：context_length 从模型里拿
            ctx_len = getattr(self.model, "context_length", 77)
            text = self.tokenizer(prompts, context_length=ctx_len).to(device)
            txt = self.model.encode_text(text, normalize=True)  # [C, D]
        self.register_buffer("text_features", txt, persistent=True)

    def _scale_bias(self):
        scale = self.model.logit_scale.exp() if hasattr(self.model, "logit_scale") else 1.0
        bias = self.model.logit_bias if hasattr(self.model, "logit_bias") else 0.0
        return scale, bias

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        image: [B,3,H,W] 必须使用 self.preprocess（或完全等价的 transform）处理过
        """
        img = self.model.encode_image(image, normalize=True)  # [B, D]
        scale, bias = self._scale_bias()
        logits_global = (img @ self.text_features.t()) * scale + bias  # [B, C]

        # 先保证评测跑通：local=global
        logits_local = logits_global
        return logits_local, logits_global


# -----------------------------
# 3) Trainer：支持训练的版本
# -----------------------------
@TRAINER_REGISTRY.register()
class SigLIP2_Trainable(TrainerX):
    """
    可训练的SigLIP2
    - 支持冻结global branch，只训练local aggregation
    - 单标签: evaluator_type in ["classification","softmax","ce","single"] -> process(global, label, mo_aux=local)
    - 多标签: else -> process(local, label, global)
    """

    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
            print("🔍 Do evaluation on {} set".format(split))
        else:
            split = "test"
            data_loader = self.test_loader
            print("🔍 Do evaluation on test set")

        evaluator_type = self.cfg.TEST.EVALUATOR.lower()

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            image, label = self.parse_batch_test(batch)
            logits_local, logits_global = self.model(image)

            if evaluator_type in ["classification", "softmax", "ce", "single"]:
                self.evaluator.process(logits_global, label, mo_aux=logits_local)
            else:
                self.evaluator.process(logits_local, label, logits_global)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = "{}/{}".format(split, k)
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        # 获取聚合方法（从配置中读取，默认为'gap'）
        aggregation = getattr(cfg.MODEL, "LOCAL_AGGREGATION", "gap")
        trainable = getattr(cfg.MODEL, "TRAINABLE_LOCAL", False)
        num_patches = getattr(cfg.MODEL, "NUM_PATCHES", 256)
        embed_dim = getattr(cfg.MODEL, "EMBED_DIM", 1152)

        print(f"🔧 Using local aggregation method: {aggregation}")
        print(f"🔧 Trainable local branch: {trainable}")

        print(f"🔧 Loading SigLIP2 via open_clip (backbone: {cfg.MODEL.BACKBONE.NAME})")
        base_model, preprocess, tokenizer, used_id = load_siglip2_to_device(cfg, self.device)
        print(f"✅ SigLIP2 loaded from: {used_id}")
        print("visual type:", type(base_model.visual))
        print("visual proj-related keys:", [k for k in dir(base_model.visual) if ("proj" in k.lower() or "head" in k.lower() or "project" in k.lower() or "fc" in k.lower())])

        prompts = [f"a photo of a {c.replace('_',' ')}." for c in classnames]
        text = tokenizer(prompts, context_length=base_model.context_length).to(self.device)
        with torch.no_grad():
            text_features = base_model.encode_text(text, normalize=True)

        self.model = SigLIP2LocalGlobal(
            base_model,
            text_features,
            aggregation=aggregation,
            num_patches=num_patches,
            trainable=trainable,
            embed_dim=embed_dim
        ).to(self.device)

        # 注册到 dassl
        self.register_model("model", self.model)

        # 很关键：把 preprocess 暴露出去，供你在 dataset/loader 里替换 transform
        # 否则如果继续用 CLIP 的 mean/std，zero-shot 指标会明显不对
        self.siglip2_preprocess = preprocess

    def parse_batch_train(self, batch):
        image = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return image, label

    def parse_batch_test(self, batch):
        image = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return image, label

    def forward_backward(self, batch):
        """训练时的前向和反向传播"""
        image, label = self.parse_batch_train(batch)
        logits_local, logits_global = self.model(image)
        
        # 使用融合的logits进行训练
        # evaluator会决定如何融合local和global
        evaluator_type = self.cfg.TEST.EVALUATOR.lower()
        
        if evaluator_type in ["classification", "softmax", "ce", "single"]:
            # 单标签：global为主，local为辅助
            loss = self.loss_func(logits_global, label)
        else:
            # 多标签：local为主，global为辅助
            loss = self.loss_func(logits_local, label)
        
        self.backward_loss(loss)
        
        loss_summary = {
            'loss': loss.item()
        }
        
        return loss_summary
