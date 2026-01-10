import os
import os.path as osp
import warnings
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dassl.engine import TRAINER_REGISTRY, TrainerX

# HF SigLIP2
from transformers import AutoProcessor, Siglip2Model


def load_siglip2_to_device(cfg, device):
    """
    cfg.MODEL.BACKBONE.NAME:
      - 优先当作 HF hub id，例如 "google/siglip2-base-patch16-224"
      - 若 HF 下载失败，再当作本地目录/权重路径（transformers from_pretrained 支持目录）
    返回: (model, processor, model_id_used)
    """
    model_id = cfg.MODEL.BACKBONE.NAME

    # 先尝试直接按 HF id 加载
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        model = Siglip2Model.from_pretrained(model_id)
        model = model.to(device)
        return model, processor, model_id
    except Exception as e1:
        # 再尝试本地目录
        if osp.exists(model_id):
            try:
                processor = AutoProcessor.from_pretrained(model_id)
                model = Siglip2Model.from_pretrained(model_id)
                model = model.to(device)
                return model, processor, model_id
            except Exception as e2:
                raise RuntimeError(
                    f"SigLIP2 加载失败。HF id 与本地路径均失败。\n"
                    f"HF error: {type(e1).__name__}: {e1}\n"
                    f"Local error: {type(e2).__name__}: {e2}\n"
                )
        raise RuntimeError(
            f"SigLIP2 加载失败，且给定 NAME 不存在于本地：{model_id}\n"
            f"HF error: {type(e1).__name__}: {e1}"
        )


# -----------------------------
# 2) SigLIP2 FixedPrompt 模型壳：输出 (local, global)
# -----------------------------
class SigLIP2(nn.Module):
    """
    train-free (frozen) SigLIP2 + 固定模板 prompt
    - forward(image_tensor[B,3,H,W]) -> (logits_local[B,C], logits_global[B,C])
    - local 分支：token-level logits 做 softmax over tokens，再加权求和
    - 如果某些 transformers 版本不支持 token 走 projection，则自动回退 local=global
    """

    def __init__(self, cfg, classnames: List[str], siglip2_model: Siglip2Model, processor: AutoProcessor):
        super().__init__()
        self.cfg = cfg
        self.classnames = classnames
        self.model = siglip2_model
        self.processor = processor

        # train-free：全冻结
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        # 固定模板：如果你想跟 CUSTOM_TEMPLATES 一致，也可以从 cfg.DATASET.NAME 取
        self.template = "a photo of a {}."

        # 预计算 text_features（buffer，避免每个 batch 重算）
        text_features = self._build_text_features()
        self.register_buffer("text_features", text_features, persistent=True)

    @torch.no_grad()
    def _build_text_features(self) -> torch.Tensor:
        prompts = [self.template.format(c.replace("_", " ")) for c in self.classnames]
        text_inputs = self.processor(text=prompts, padding=True, return_tensors="pt").to(
            next(self.model.parameters()).device
        )

        # 只跑 text tower
        text_out = self.model.text_model(**text_inputs)

        # 取 pooler_output（优先）
        if hasattr(text_out, "pooler_output") and text_out.pooler_output is not None:
            txt = text_out.pooler_output
        else:
            txt = text_out.last_hidden_state[:, -1, :]

        # 投影到 joint embedding
        if hasattr(self.model, "text_projection") and self.model.text_projection is not None:
            txt = self.model.text_projection(txt)

        txt = F.normalize(txt, dim=-1)
        return txt  # [C, D]

    def _logit_scale(self) -> torch.Tensor:
        if hasattr(self.model, "logit_scale"):
            return self.model.logit_scale.exp()
        return torch.tensor(1.0, device=next(self.model.parameters()).device)

    @torch.no_grad()
    def encode_image_global(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        pixel_values: [B,3,H,W] 已按 SigLIP2 processor 的 mean/std 做过 Normalize，并 resize 到模型默认输入
        return: [B, D] normalized
        """
        vision_out = self.model.vision_model(pixel_values=pixel_values)

        if hasattr(vision_out, "pooler_output") and vision_out.pooler_output is not None:
            pooled = vision_out.pooler_output
        else:
            pooled = vision_out.last_hidden_state[:, 0, :]

        if hasattr(self.model, "vision_projection") and self.model.vision_projection is not None:
            img = self.model.vision_projection(pooled)
        else:
            img = pooled

        img = F.normalize(img, dim=-1)
        return img

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = self._logit_scale()

        # global logits
        img_g = self.encode_image_global(pixel_values)          # [B, D]
        logits_global = scale * (img_g @ self.text_features.t())  # [B, C]

        # local logits: token 聚合（可能回退）
        try:
            vision_out = self.model.vision_model(pixel_values=pixel_values)
            tokens = vision_out.last_hidden_state  # [B, 1+N, Hv]

            # 将 tokens 投影到 joint embedding space
            # 兼容两种情况：vision_projection 是 Linear 或是仅支持 pooled
            if hasattr(self.model, "vision_projection") and self.model.vision_projection is not None:
                proj = self.model.vision_projection
                if isinstance(proj, nn.Linear):
                    tok = proj(tokens)  # [B, 1+N, D]
                else:
                    # 有些实现不接受 [B,N,H]，直接抛异常后回退
                    tok = proj(tokens)
            else:
                tok = tokens

            tok = F.normalize(tok, dim=-1)  # [B, 1+N, D]

            logits_tok = scale * torch.einsum("bnd,cd->bnc", tok, self.text_features)  # [B, N, C]
            w = torch.softmax(logits_tok, dim=1)                                       # [B, N, C]
            logits_local = torch.sum(logits_tok * w, dim=1)                            # [B, C]
        except Exception as e:
            warnings.warn(
                f"[SigLIP2] token-local 分支不可用，回退 local=global。原因：{type(e).__name__}: {e}"
            )
            logits_local = logits_global

        return logits_local, logits_global


@TRAINER_REGISTRY.register()
class SigLIP2(TrainerX):
    """
    只用于 train-free 测试（不建 optimizer/sched）
    test() 与你给出的 evaluator-type aware 分支一致：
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

        print(f"🔧 Loading SigLIP2 (backbone: {cfg.MODEL.BACKBONE.NAME})")
        siglip2_model, processor, used_id = load_siglip2_to_device(cfg, self.device)
        print(f"✅ SigLIP2 loaded from: {used_id}")

        # 构建模型壳：固定 prompt -> text_features；forward 输出 (local, global)
        self.model = SigLIP2ImageLNFixedPrompt(cfg, classnames, siglip2_model, processor).to(self.device)

        # 注册到 dassl（只测试，不需要 optimizer/scheduler）
        self.register_model("model", self.model)

        # 你后面若想让 dataloader 的 transform 对齐 SigLIP2，可用 processor.image_processor
        # 这里把 processor 存起来给你外部用（可选）
        self.siglip2_processor = processor

    def parse_batch_train(self, batch):
        # 如果你后续也想 train-free 跑一遍 train loader（一般不需要），保留接口
        image = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return image, label

    def parse_batch_test(self, batch):
        # 这里按你工程里原来的约定来；如果你已有 TrainerX 的实现，可删除并复用父类
        image = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return image, label
