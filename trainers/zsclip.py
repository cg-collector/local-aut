import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.model import convert_weights


from .Caption_dual import PromptLearner, TextEncoder
from .utils import ranking_loss, soft_cross_entropy, softmax_sigmoid_BCEloss, \
    norm_logits_BCEloss, sigmoid_focal_loss, sigmoid_ASL_loss, dualcoop_loss
from .imagenet_templates import IMAGENET_TEMPLATES, IMAGENET_TEMPLATES_SELECT
from tqdm import tqdm

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}."
}

import os.path as osp
from dassl.engine import TRAINER_REGISTRY, TrainerX
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


# class CLIPImageLNFinetune(nn.Module):
#     def __init__(self, clip_model, last_k_vit: int = 2, resnet_stage: str = "layer4"):
#         super().__init__()
#         self.visual = clip_model.visual
#         self.logit_scale = clip_model.logit_scale
#         self.dtype = clip_model.dtype

#         # 1) 先全冻结
#         for p in self.visual.parameters():
#             p.requires_grad = False
#         if hasattr(clip_model, "logit_scale"):
#             clip_model.logit_scale.requires_grad = False  # 建议冻结温度

#         # 2) 区分 ViT / ResNet
#         if hasattr(self.visual, "transformer"):  # ViT
#             blocks = self.visual.transformer.resblocks
#             n = len(blocks)
#             keep_range = range(max(0, n - last_k_vit), n)  # 最后 K 个 block
#             for i in keep_range:
#                 blk = blocks[i]
#                 for m in blk.modules():
#                     if isinstance(m, nn.LayerNorm):
#                         for p in m.parameters(recurse=False):
#                             p.requires_grad = True
#             # ln_post
#             if hasattr(self.visual, "ln_post"):
#                 for p in self.visual.ln_post.parameters(recurse=False):
#                     p.requires_grad = True

#         else:  # ResNet（如 RN50）
#             stage = getattr(self.visual, resnet_stage, None)  # layer4
#             if stage is not None:
#                 for m in stage.modules():
#                     if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.BatchNorm1d)):
#                         for p in m.parameters(recurse=False):
#                             p.requires_grad = True


#     def forward(self, image):
#         x = self.visual(image.type(self.dtype))
#         x = x / x.norm(dim=-1, keepdim=True)
#         return x


class CLIPImageLNFinetune(nn.Module):
    """
    LN 微调 + DualCoOp 双提示（正/负） + 局部分支（类特定区域聚合）
    - 兼容 ViT / ResNet 视觉骨干
    - 训练时只优化 PromptLearner 和你放开的 LN
    - forward 返回 (logits_local, logits_global)，你可以主用 local, global 作为辅助
    """
    def __init__(self, cfg, classnames, clip_model, last_k_vit: int = 4, resnet_stage: str = "layer4"):
        super().__init__()
        self.clip = clip_model
        self.visual = clip_model.visual
        self.dtype = clip_model.dtype

        # 1) 冻结骨干与 CLIP 的全局温度
        for p in self.clip.parameters():
            p.requires_grad = False
        if hasattr(clip_model, "logit_scale"):
            clip_model.logit_scale.requires_grad = False

        # 2) 只放开末端 LN（与原来一致）
        if hasattr(self.visual, "transformer"):  # ViT
            blocks = self.visual.transformer.resblocks
            for i in range(max(0, len(blocks)-last_k_vit), len(blocks)):
                for m in blocks[i].modules():
                    if isinstance(m, nn.LayerNorm):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            if hasattr(self.visual, "ln_post"):
                for p in self.visual.ln_post.parameters(recurse=False):
                    p.requires_grad = True
            # ViT 需要这些映射以得到 patch 表征
            self.vit_ln_post = self.visual.ln_post
            self.vit_proj = self.visual.proj  # [768->512]
            self.is_vit = True
        else:
            # ResNet：保留 stage BN/LN 可训练（你原逻辑）
            stage = getattr(self.visual, resnet_stage, None)
            if stage is not None:
                for m in stage.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.BatchNorm1d)):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            # 取 attnpool 内部的 v_proj / c_proj 用于将 conv 特征映射到文本空间
            self.v_linear_weight = self.visual.attnpool.v_proj.weight
            self.v_linear_bias  = self.visual.attnpool.v_proj.bias
            self.c_linear_weight = self.visual.attnpool.c_proj.weight
            self.c_linear_bias  = self.visual.attnpool.c_proj.bias
            self.is_vit = False

        # 3) 双提示 + 文本编码（复用 Caption_dual 的实现）
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model)  # 正/负 ctx + 温度
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)  # EOT 取特征（与 CLIP encode_text 一致）

    # ---------- 公用：编码文本（正/负） ----------
    def _encode_text_pos_neg(self):
        prompts, prompts_neg, temperature, spatial_T = self.prompt_learner()  # 含 learnable 温度
        txt_pos = self.text_encoder(prompts, self.tokenized_prompts)       # [C, D]
        txt_neg = self.text_encoder(prompts_neg, self.tokenized_prompts)   # [C, D]
        txt_pos = F.normalize(txt_pos, dim=-1)
        txt_neg = F.normalize(txt_neg, dim=-1)
        return txt_pos, txt_neg, temperature, spatial_T

    # ---------- 公用：全局图像特征 ----------
    def _encode_image_global(self, image):
        g = self.visual(image.type(self.dtype))    # ViT: CLS；ResNet: AttnPool 输出
        return F.normalize(g, dim=-1)              # [B, D]

    # ---------- ViT：获取所有 tokens（CLS + patches） ----------
    def _encode_image_tokens_vit(self, x):
        vis = self.visual
        x = x.type(vis.conv1.weight.dtype)
        x = vis.conv1(x)                                     # [B, C, H, W]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)  # [B, HW, C]
        cls = vis.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)                       # [B, 1+HW, C]
        x = x + vis.positional_embedding.to(x.dtype)
        x = vis.ln_pre(x)
        x = x.permute(1,0,2)
        x = vis.transformer(x)
        x = x.permute(1,0,2)                                 # [B, 1+HW, C]
        return x

    # ---------- ResNet：获取 conv4 的特征图 ----------
    def _encode_image_feats_resnet(self, x):
        # 参考你 DenseCLIP.encode_image 的 stem 写法
        def stem(inp):
            v = self.visual
            for conv, bn in [(v.conv1, v.bn1), (v.conv2, v.bn2), (v.conv3, v.bn3)]:
                inp = v.relu(bn(conv(inp)))
            return v.avgpool(inp)
        v = self.visual
        x = x.type(v.conv1.weight.dtype)
        x = stem(x)
        x = v.layer1(x); x = v.layer2(x); x = v.layer3(x); x = v.layer4(x)  # [B, C, H, W]
        return x

    def forward(self, image):
        # 文本（正/负）+ learnable 温度
        txt_pos, txt_neg, T_logit, T_spatial = self._encode_text_pos_neg()
        scale = T_logit.exp()

        # ===== 全局分支：与 DenseCLIP 一致（正/负各一条）=====
        img_global = self._encode_image_global(image)              # [B, D]
        logits_g_pos = scale * (img_global @ txt_pos.t())          # [B, C]
        logits_g_neg = scale * (img_global @ txt_neg.t())          # [B, C]
        logits_global = logits_g_pos - logits_g_neg                # [B, C]

        # ===== 局部分支（类特定区域聚合）=====
        if self.is_vit:
            # ViT：取所有 token（CLS+patch），用 ln_post + proj 投到 512，再与文本做相似度
            tokens = self._encode_image_tokens_vit(image)          # [B, 1+HW, 768]
            patches = self.vit_ln_post(tokens) @ self.vit_proj     # [B, 1+HW, 512]
            patches = F.normalize(patches, dim=-1)                 # [B, N, 512]
            # 与文本的相似度：B x N x C
            logits_tok_pos = scale * torch.einsum("bnm,cm->bnc", patches, txt_pos)
            logits_tok_neg = scale * torch.einsum("bnm,cm->bnc", patches, txt_neg)
            # 只用“正路”作为注意力，沿 N 做 softmax（论文/你代码皆如此）
            w = torch.softmax(logits_tok_pos * T_spatial.exp(), dim=1)  # [B, N, C]
            logits_loc_pos = torch.sum(logits_tok_pos * w, dim=1)       # [B, C]
            logits_loc_neg = torch.sum(logits_tok_neg * w, dim=1)       # [B, C]
            logits_local = logits_loc_pos - logits_loc_neg              # [B, C]
        else:
            # ResNet：把 conv 特征经 attnpool 的 v_proj / c_proj 映射到文本空间
            feat = self._encode_image_feats_resnet(image)               # [B, C, H, W]
            B, C, H, W = feat.shape
            x = feat.reshape(B, C, H*W).permute(2,0,1)                  # [HW, B, C]
            x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
            x = F.linear(x, self.c_linear_weight, self.c_linear_bias)   # [HW, B, 512]
            x = F.normalize(x, dim=-1)
            # 与文本相似度： [HW,B,C]
            logits_hw_pos = scale * (x @ txt_pos.t())
            logits_hw_neg = scale * (x @ txt_neg.t())
            # 空间 softmax（正路作为注意力）
            w = torch.softmax(logits_hw_pos * T_spatial.exp(), dim=0)   # [HW, B, C]
            logits_loc_pos = torch.sum(logits_hw_pos * w, dim=0)        # [B, C]
            logits_loc_neg = torch.sum(logits_hw_neg * w, dim=0)        # [B, C]
            logits_local = logits_loc_pos - logits_loc_neg              # [B, C]

        # 输出两个分支，训练时主用 local，global 作为辅助
        return logits_local, logits_global

class CLIPImageLNFinetune_fixedPrompt(nn.Module):
    """
    LN 微调 + 固定模版 prompt
    - 不使用 PromptLearner，直接用固定模板生成 text_features
    - forward 返回 (logits_local, logits_global)
    """
    def __init__(self, cfg, classnames, clip_model, last_k_vit: int = 4, resnet_stage: str = "layer4"):
        super().__init__()
        self.clip = clip_model
        self.visual = clip_model.visual
        self.dtype = clip_model.dtype

        # 1) 冻结骨干与 CLIP 的全局温度
        for p in self.clip.parameters():
            p.requires_grad = False
        if hasattr(clip_model, "logit_scale"):
            clip_model.logit_scale.requires_grad = False

        # 2) 只放开末端 LN（与原来一致）
        if hasattr(self.visual, "transformer"):  # ViT
            print("------------------------------------")
            blocks = self.visual.transformer.resblocks
            for i in range(max(0, len(blocks)-last_k_vit), len(blocks)):
                for m in blocks[i].modules():
                    if isinstance(m, nn.LayerNorm):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            if hasattr(self.visual, "ln_post"):
                for p in self.visual.ln_post.parameters(recurse=False):
                    p.requires_grad = True
            # ViT 需要这些映射以得到 patch 表征
            self.vit_ln_post = self.visual.ln_post
            self.vit_proj = self.visual.proj  # [768->512]
            self.is_vit = True
        else:
            # ResNet：保留 stage BN/LN 可训练
            print("------------------------------------")

            stage = getattr(self.visual, resnet_stage, None)
            if stage is not None:
                for m in stage.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.BatchNorm1d)):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            # 取 attnpool 内部的 v_proj / c_proj 用于将 conv 特征映射到文本空间
            self.v_linear_weight = self.visual.attnpool.v_proj.weight
            self.v_linear_bias  = self.visual.attnpool.v_proj.bias
            self.c_linear_weight = self.visual.attnpool.c_proj.weight
            self.c_linear_bias  = self.visual.attnpool.c_proj.bias
            self.is_vit = False

        # self.logit_scale = self.clip.logit_scale
        # self.logit_scale.requires_grad = True

        # 3) 固定模板生成 text features
        template = "a photo of a {}."
        prompts = [template.format(c.replace("_", " ")) for c in classnames]
        tokenized = torch.cat([clip.tokenize(p) for p in prompts]).to(next(clip_model.parameters()).device)

        with torch.no_grad():
            text_features = clip_model.encode_text(tokenized)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.text_features = text_features   # [num_classes, D]
        self.logit_scale = clip_model.logit_scale

    # ---------- 全局图像特征 ----------
    def _encode_image_global(self, image):
        g = self.visual(image.type(self.dtype))    # ViT: CLS；ResNet: AttnPool 输出
        return F.normalize(g, dim=-1)              # [B, D]

    # ---------- ViT：获取所有 tokens（CLS + patches） ----------
    def _encode_image_tokens_vit(self, x):
        vis = self.visual
        x = x.type(vis.conv1.weight.dtype)
        x = vis.conv1(x)                                     # [B, C, H, W]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)  # [B, HW, C]
        cls = vis.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)                       # [B, 1+HW, C]
        x = x + vis.positional_embedding.to(x.dtype)
        x = vis.ln_pre(x)
        x = x.permute(1,0,2)
        x = vis.transformer(x)
        x = x.permute(1,0,2)                                 # [B, 1+HW, C]
        return x

    # ---------- ResNet：获取 conv4 的特征图 ----------
    def _encode_image_feats_resnet(self, x):
        def stem(inp):
            v = self.visual
            for conv, bn in [(v.conv1, v.bn1), (v.conv2, v.bn2), (v.conv3, v.bn3)]:
                inp = v.relu(bn(conv(inp)))
            return v.avgpool(inp)
        v = self.visual
        x = x.type(v.conv1.weight.dtype)
        x = stem(x)
        x = v.layer1(x); x = v.layer2(x); x = v.layer3(x); x = v.layer4(x)  # [B, C, H, W]
        return x

    def forward(self, image):
        # ===== 全局分支 =====
        img_global = self._encode_image_global(image)              # [B, D]
        logits_global = self.logit_scale.exp() * (img_global @ self.text_features.t())  # [B, C]
        
        # ✨ 缓存一份 student 的全局特征
        self.feat_global = img_global             # [B, D]
        # ===== 局部分支 =====
        if self.is_vit:
            tokens = self._encode_image_tokens_vit(image)          # [B, 1+HW, 768]
            patches = self.vit_ln_post(tokens) @ self.vit_proj     # [B, 1+HW, 512]
            patches = F.normalize(patches, dim=-1)                 # [B, N, 512]

            logits_tok = self.logit_scale.exp() * torch.einsum("bnm,cm->bnc", patches, self.text_features)
            w = torch.softmax(logits_tok, dim=1)                   # [B, N, C]
            logits_local = torch.sum(logits_tok * w, dim=1)        # [B, C]
        else:
            feat = self._encode_image_feats_resnet(image)          # [B, C, H, W]
            B, C, H, W = feat.shape
            x = feat.reshape(B, C, H*W).permute(2,0,1)             # [HW, B, C]
            x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
            x = F.linear(x, self.c_linear_weight, self.c_linear_bias)   # [HW, B, 512]
            x = F.normalize(x, dim=-1)
            logits_hw = self.logit_scale.exp() * (x @ self.text_features.t())   # [HW, B, C]
            w = torch.softmax(logits_hw, dim=0)                    # [HW, B, C]
            logits_local = torch.sum(logits_hw * w, dim=0)         # [B, C]

        return logits_local, logits_global

class CLIPImageLNFinetune_fixedPromptPosNeg(nn.Module):
    """
    LN 微调 + 固定模版 prompt (正/负两套)
    - 正提示词: "a photo of a {}."
    - 负提示词: "not a photo of {}."
    """
    def __init__(self, cfg, classnames, clip_model, last_k_vit: int = 4, resnet_stage: str = "layer4"):
        super().__init__()
        self.clip = clip_model
        self.visual = clip_model.visual
        self.dtype = clip_model.dtype

        # 1) 冻结 backbone & logit_scale
        for p in self.clip.parameters():
            p.requires_grad = False

        # 2) 只解冻末端 LN
        if hasattr(self.visual, "transformer"):  # ViT
            blocks = self.visual.transformer.resblocks
            for i in range(max(0, len(blocks)-last_k_vit), len(blocks)):
                for m in blocks[i].modules():
                    if isinstance(m, nn.LayerNorm):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            if hasattr(self.visual, "ln_post"):
                for p in self.visual.ln_post.parameters(recurse=False):
                    p.requires_grad = True
            self.vit_ln_post = self.visual.ln_post
            self.vit_proj = self.visual.proj
            self.is_vit = True
        else:  # ResNet
            stage = getattr(self.visual, resnet_stage, None)
            if stage is not None:
                for m in stage.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.BatchNorm1d)):
                        for p in m.parameters(recurse=False):
                            p.requires_grad = True
            self.v_linear_weight = self.visual.attnpool.v_proj.weight
            self.v_linear_bias  = self.visual.attnpool.v_proj.bias
            self.c_linear_weight = self.visual.attnpool.c_proj.weight
            self.c_linear_bias  = self.visual.attnpool.c_proj.bias
            self.is_vit = False

        # 3) 固定模版生成 text features (正/负)
        template_pos = "a photo of a {}."
        template_neg = "not a photo of {}."
        print(f"Initial positive context:: \"{template_pos}\"")
        print(f"Initial negative context:: \"{template_neg}\"")

        prompts_pos = [template_pos.format(c.replace("_", " ")) for c in classnames]
        prompts_neg = [template_neg.format(c.replace("_", " ")) for c in classnames]

        tokenized_pos = torch.cat([clip.tokenize(p) for p in prompts_pos]).to(next(clip_model.parameters()).device)
        tokenized_neg = torch.cat([clip.tokenize(p) for p in prompts_neg]).to(next(clip_model.parameters()).device)

        with torch.no_grad():
            txt_pos = clip_model.encode_text(tokenized_pos)
            txt_neg = clip_model.encode_text(tokenized_neg)
            txt_pos = txt_pos / txt_pos.norm(dim=-1, keepdim=True)
            txt_neg = txt_neg / txt_neg.norm(dim=-1, keepdim=True)

        self.text_features_pos = txt_pos   # [C, D]
        self.text_features_neg = txt_neg   # [C, D]
        self.logit_scale = clip_model.logit_scale

    # ---------- encode image ----------
    def _encode_image_global(self, image):
        g = self.visual(image.type(self.dtype))    
        return F.normalize(g, dim=-1)  # [B, D]

    def _encode_image_tokens_vit(self, x):
        vis = self.visual
        x = x.type(vis.conv1.weight.dtype)
        x = vis.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)
        cls = vis.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)
        x = x + vis.positional_embedding.to(x.dtype)
        x = vis.ln_pre(x)
        x = x.permute(1,0,2)
        x = vis.transformer(x)
        x = x.permute(1,0,2)
        return x

    def _encode_image_feats_resnet(self, x):
        def stem(inp):
            v = self.visual
            for conv, bn in [(v.conv1, v.bn1), (v.conv2, v.bn2), (v.conv3, v.bn3)]:
                inp = v.relu(bn(conv(inp)))
            return v.avgpool(inp)
        v = self.visual
        x = x.type(v.conv1.weight.dtype)
        x = stem(x)
        x = v.layer1(x); x = v.layer2(x); x = v.layer3(x); x = v.layer4(x)
        return x

    def forward(self, image):
        txt_pos = self.text_features_pos
        txt_neg = self.text_features_neg
        scale = self.logit_scale.exp()

        # ===== 全局分支 =====
        img_global = self._encode_image_global(image)              
        logits_g_pos = scale * (img_global @ txt_pos.t())          
        logits_g_neg = scale * (img_global @ txt_neg.t())          
        logits_global = logits_g_pos - logits_g_neg                

        # ===== 局部分支 =====
        if self.is_vit:
            tokens = self._encode_image_tokens_vit(image)          
            patches = self.vit_ln_post(tokens) @ self.vit_proj     
            patches = F.normalize(patches, dim=-1)                 
            logits_tok_pos = scale * torch.einsum("bnm,cm->bnc", patches, txt_pos)
            logits_tok_neg = scale * torch.einsum("bnm,cm->bnc", patches, txt_neg)
            w = torch.softmax(logits_tok_pos, dim=1)               
            logits_loc_pos = torch.sum(logits_tok_pos * w, dim=1)  
            logits_loc_neg = torch.sum(logits_tok_neg * w, dim=1)  
            logits_local = logits_loc_pos - logits_loc_neg         
        else:
            feat = self._encode_image_feats_resnet(image)          
            B, C, H, W = feat.shape
            x = feat.reshape(B, C, H*W).permute(2,0,1)             
            x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
            x = F.linear(x, self.c_linear_weight, self.c_linear_bias)   
            x = F.normalize(x, dim=-1)
            logits_hw_pos = scale * (x @ txt_pos.t())
            logits_hw_neg = scale * (x @ txt_neg.t())
            w = torch.softmax(logits_hw_pos, dim=0)                    
            logits_loc_pos = torch.sum(logits_hw_pos * w, dim=0)       
            logits_loc_neg = torch.sum(logits_hw_neg * w, dim=0)       
            logits_local = logits_loc_pos - logits_loc_neg             

        return logits_local, logits_global


@TRAINER_REGISTRY.register()
class ZeroshotCLIP_LN(TrainerX):
    @torch.no_grad()
    def test(self, split=None):
        """Evaluation pipeline with evaluator-type aware branch selection."""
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

            # 🔀 自动选择分支
            if evaluator_type in ["softmax", "ce", "single"]:
                # 单标签任务：主用 global，local 作为可选辅通道交给 Classification
                # （Classification 内部会根据 cfg.TEST.EVALUATOR_ACT 选择主/辅/融合）
                self.evaluator.process(logits_global, label, mo_aux=logits_local)
            else:
                # 多标签任务：主用 local，global 可选作为辅助（当前版本忽略）
                # print("multi-label evaluation.")
                self.evaluator.process(logits_local, label, logits_global)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = "{}/{}".format(split, k)
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    
    def check_cfg(self, cfg):
        assert cfg.TRAINER.Caption.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        print(f"🔧 Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")

        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.Caption.PREC in ["fp32", "amp"]:
            clip_model.float()

        clip_model.to(self.device) 

        # 以下是正负可学习的prompt
        # self.model = CLIPImageLNFinetune(self.cfg, classnames, clip_model).to(self.device)
        # trainable = [p for p in self.model.parameters() if p.requires_grad]  # 只会包含 PromptLearner + LN
                #教师：只多一份 image encoder（visual），参数固定
        self.teacher_visual = copy.deepcopy(clip_model.visual).to(self.device)
        for p in self.teacher_visual.parameters():
            p.requires_grad = False
        self.teacher_visual.eval()
        self.logit_scale_teacher = clip_model.logit_scale.exp().detach().clone()
        # 使用固定模版 prompt 版本，不再加载 PromptLearner
        self.model = CLIPImageLNFinetune_fixedPrompt(self.cfg, classnames, clip_model).to(self.device)
        trainable = [p for p in self.model.parameters() if p.requires_grad]  # 这里只会包含 LN 参数

        # 收集可训练参数
        trainable_params = []
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                trainable_params.append(p)
                print(f"[Trainable] {name} | shape: {tuple(p.shape)}")
        print(f"Total trainable params: {sum(p.numel() for p in trainable_params)}")
        self.optim = build_optimizer(trainable, cfg.OPTIM)

        # Optimizer & Scheduler
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("model", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.Caption.PREC == "amp" else None

        # if torch.cuda.device_count() > 1:
        #     print(f"Using {torch.cuda.device_count()} GPUs")
        #     self.model = nn.DataParallel(self.model)

        # --------------损失函数相关------------------
        self.loss_combiner = AdaptiveWeightedLoss(base_weight=0.3, ramp_epochs=5, ema_beta=0.98).to(self.device)
        self.ema_main = 1.0
        self.ema_aux  = 1.0
        self.ema_beta = 0.98   # EMA 衰减，可按 0.97~0.995 试
    @torch.no_grad()
    def _get_teacher_logits(self, images):
        """
        使用 teacher_visual 计算一张图的
        - teacher_logits_global: 全局 CLS 分支 [B, C]
        - teacher_logits_local : patch 注意力聚合分支 [B, C]（仅 ViT，ResNet 走 conv grid 聚合）

        返回: logits_local_t, logits_global_t
        """
        vis = self.teacher_visual
        text_features = self.model.text_features          # [num_classes, D]

        B = images.size(0)

        # ====== 全局分支（CLS / AttnPool）======
        # 和学生的 _encode_image_global 一致，但用 teacher_visual
        x_global = images.type(next(vis.parameters()).dtype)
        g = vis(x_global)                                 # ViT: CLS; ResNet: AttnPool 输出   [B, D]
        g = F.normalize(g, dim=-1)
        logits_global_t = self.logit_scale_teacher * (g @ text_features.t())   # [B, C]

        # ====== 局部分支 ======
        if hasattr(vis, "transformer"):   # ----- ViT -----
            x = images.type(vis.conv1.weight.dtype)
            x = vis.conv1(x)                                      # [B, C, H, W]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, HW, C]
            cls = vis.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
            x = torch.cat([cls, x], dim=1)                        # [B, 1+HW, C]
            x = x + vis.positional_embedding.to(x.dtype)
            x = vis.ln_pre(x)
            x = x.permute(1, 0, 2)
            x = vis.transformer(x)
            tokens = x.permute(1, 0, 2)                           # [B, 1+HW, Cvit]

            # 映射到 CLIP 语义空间并归一化
            patches = vis.ln_post(tokens) @ vis.proj              # [B, 1+HW, D]
            patches = F.normalize(patches, dim=-1)                # [B, N, D]

            # teacher 的 patch-level logits
            logits_tok_t = self.logit_scale_teacher * torch.einsum(
                "bnm,cm->bnc", patches, text_features
            )                                                     # [B, N, C]

            # 和学生 local 分支完全一样的注意力聚合
            w_t = torch.softmax(logits_tok_t, dim=1)              # [B, N, C]
            logits_local_t = torch.sum(logits_tok_t * w_t, dim=1) # [B, C]

        else:                          # ----- ResNet -----
            # 和学生 forward 的 ResNet 分支完全对齐
            def stem(inp):
                v = vis
                for conv, bn in [(v.conv1, v.bn1), (v.conv2, v.bn2), (v.conv3, v.bn3)]:
                    inp = v.relu(bn(conv(inp)))
                return v.avgpool(inp)

            v = vis
            x = images.type(v.conv1.weight.dtype)
            x = stem(x)
            x = v.layer1(x); x = v.layer2(x); x = v.layer3(x); x = v.layer4(x)   # [B, C, H, W]

            B, C, H, W = x.shape
            x = x.reshape(B, C, H * W).permute(2, 0, 1)                           # [HW, B, C]

            # 用 attnpool 的 v_proj / c_proj 映射到文本空间
            x = F.linear(x, v.attnpool.v_proj.weight, v.attnpool.v_proj.bias)
            x = F.linear(x, v.attnpool.c_proj.weight, v.attnpool.c_proj.bias)     # [HW, B, D]
            x = F.normalize(x, dim=-1)

            logits_hw_t = self.logit_scale_teacher * (x @ text_features.t())                 # [HW, B, C]
            w_t = torch.softmax(logits_hw_t, dim=0)                               # [HW, B, C]
            logits_local_t = torch.sum(logits_hw_t * w_t, dim=0)                  # [B, C]

        return logits_local_t, logits_global_t
    

    def compute_kd_loss(
    self,
    kd_type: str,
    logits_local_s, logits_global_s,    # student logits: [B, C]
    logits_local_t, logits_global_t,    # teacher logits: [B, C]
    T: float = 2.0):
        """
        统一 KD 计算:
        - 'none'      : 不做 KD
        - 'bce'       : BCE 蒸馏 (teacher prob 当 soft label)
        - 'kl'        : KL 蒸馏 (teacher prob 当分布结构)
        - 'ce_global' : 只在 global 分支做 soft CE 蒸馏 (softmax over classes)

        返回:
        kd_local  : 标量 tensor
        kd_global : 标量 tensor
        """
        kd_type = (kd_type or "none").lower()

        zero_local  = logits_local_s.new_tensor(0.0)
        zero_global = logits_global_s.new_tensor(0.0)

        if kd_type == "none":
            return zero_local, zero_global

        # ===== 1) teacher 概率 (多标签 → sigmoid; 单分布 → softmax, 下面分支分别处理) =====
        with torch.no_grad():
            # 多标签 sigmoid teacher prob
            p_local_t_sig  = torch.sigmoid(logits_local_t  / T)
            p_global_t_sig = torch.sigmoid(logits_global_t / T)

        if kd_type == "bce":
            # ----- BCE 蒸馏: teacher 概率当成软标签 -----
            kd_local = F.binary_cross_entropy_with_logits(
                logits_local_s,  p_local_t_sig,  reduction="mean"
            )
            kd_global = F.binary_cross_entropy_with_logits(
                logits_global_s, p_global_t_sig, reduction="mean"
            )
            return kd_local, kd_global

        elif kd_type == "kl":
            # ----- KL 蒸馏: 对齐 teacher 的 sigmoid 分布结构 -----
            # student prob, 同样温度 T
            p_local_s  = torch.sigmoid(logits_local_s  / T)
            p_global_s = torch.sigmoid(logits_global_s / T)

            eps = 1e-6
            p_local_s  = p_local_s.clamp(eps, 1.0 - eps)
            p_global_s = p_global_s.clamp(eps, 1.0 - eps)
            p_local_t  = p_local_t_sig.clamp(eps, 1.0 - eps)
            p_global_t = p_global_t_sig.clamp(eps, 1.0 - eps)

            # KL(student || teacher)
            kd_local = F.kl_div(
                p_local_s.log(),  p_local_t,  reduction="batchmean"
            )
            kd_global = F.kl_div(
                p_global_s.log(), p_global_t, reduction="batchmean"
            )

            kd_local  = kd_local  * (T * T)
            kd_global = kd_global * (T * T)
            return kd_local, kd_global

        elif kd_type == "ce_global":
            # ----- 只在 global 上做 softmax+CE 蒸馏 -----
            with torch.no_grad():
                p_global_t = F.softmax(logits_global_t / T, dim=-1)   # [B, C]

            log_p_global_s = F.log_softmax(logits_global_s / T, dim=-1)  # [B, C]

            ce_per_sample = -(p_global_t * log_p_global_s).sum(dim=-1)   # [B]
            kd_global = ce_per_sample.mean() * (T * T)

            # local 不蒸馏
            kd_local = zero_local
            return kd_local, kd_global

        else:
            # 未知类型: 安全起见返回 0,0
            return zero_local, zero_global


    def forward_backward(self, batch):
        cfg = self.cfg
        image, label = self.parse_batch_train(batch)
        label = label.float()

        logits_local, logits_global = self.model(image)
        weight = 1
        prec = self.cfg.TRAINER.Caption.PREC
        loss_name = str(self.cfg.TRAIN.LOSSFUNC).lower()

        # 一些超参：teacher 温度 & sup 中 teacher/label 的混合比例
        beta_feat  = float(getattr(self.cfg.TRAIN, "BETA_FEAT", 1e-4))
        beta_logit = float(getattr(self.cfg.TRAIN, "BETA_LOGIT", 5e-4))

        T = getattr(cfg.TRAIN, "TEACHER_T", 4.0)            # soft label 温度
        alpha = getattr(cfg.TRAIN, "ALPHA_TEACHER", 0.0) 
        kd_type = getattr(self.cfg.TRAIN, "KD_TYPE", "ce_global")   

        loss_feat = logits_global.new_tensor(0.0)
        loss_logit = logits_global.new_tensor(0.0)

    
        with torch.no_grad():
            # 现在 _get_teacher_logits 多返回一个 g_t
            logits_local_t, logits_global_t, feat_global_t = self._get_teacher_logits(image)

        # student 的全局特征（在 model.forward 里缓存的）
        feat_global_s = self.model.feat_global    # [B, D]

        # ✨ 特征一致性：MSE(student_global_feat, teacher_global_feat)
        loss_feat = F.mse_loss(feat_global_s, feat_global_t)

        # ✨ logit 一致性：MSE(student_global_logit, teacher_global_logit)
        # 注意：这里用原始 logits，不做 softmax/sigmoid，最稳定
        loss_logit = F.mse_loss(logits_global, logits_global_t)
        # ------- teacher：local/global logits -> soft targets -------
        # with torch.no_grad():
        #     logits_local_t, logits_global_t = self._get_teacher_logits(image)
        #     soft_targets_local  = torch.sigmoid(logits_local_t/T)
        #     soft_targets_global = torch.sigmoid(logits_global_t/T)

        def per_branch_loss(logits, label):
            if loss_name == 'sigmoid':
                return norm_logits_BCEloss(logits, label)
            elif loss_name == 'rank':
                return ranking_loss(logits, label) 
            else:
                # 默认回退 ASL
                return sigmoid_ASL_loss(logits, label)

        if prec == "amp":
            with autocast():
                loss_main = per_branch_loss(logits_local, label)
                loss_aux  = per_branch_loss(logits_global, label)
                loss = loss_main + weight * loss_aux
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            # ==== supervised loss ====
            loss_local_sup  = per_branch_loss(logits_local,  label)
            loss_global_sup = per_branch_loss(logits_global, label)
            sup_loss = loss_local_sup + loss_global_sup
            loss = sup_loss
            # ==== distillation loss ====
            # loss_local_kd  = per_branch_loss(logits_local,  soft_targets_local)
            # loss_global_kd = per_branch_loss(logits_global, soft_targets_global)

            kd_loss = 0.0
            if alpha > 0.0:
                with torch.no_grad():
                    logits_local_t, logits_global_t = self._get_teacher_logits(image)

                kd_local, kd_global = self.compute_kd_loss(
                    kd_type=kd_type,
                    logits_local_s=logits_local,
                    logits_global_s=logits_global,
                    logits_local_t=logits_local_t,
                    logits_global_t=logits_global_t,
                    T=T)
                kd_loss = kd_global + kd_local
                # 经典 KD：乘 T^2
                kd_loss = kd_loss * (T * T)
                # ==== combine ====
                # sup_loss = loss_local_sup + weight * loss_global_sup
                # kd_loss  = loss_local_kd  + weight * loss_global_kd

            # ==== 在logit上的轻微正则
            # lambda_logit = 1e-4

            # reg = (logits_local.pow(2).mean() + logits_global.pow(2).mean())
            # loss = sup_loss + lambda_logit * reg

            loss = (1 - alpha) * sup_loss + alpha * kd_loss + loss_feat * beta_feat + loss_logit * beta_logit

        # backward
        self.model_backward_and_update(loss)


        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return {
            "loss": loss.item(),
            "sup_local": loss_local_sup.item(),
            "sup_global": loss_global_sup.item(),
            "kd_loss": kd_loss.item() if alpha > 0 else 0.0,
            "kd_local": kd_local.item() if alpha > 0 else 0.0,
            "kd_global": kd_global.item() if alpha > 0 else 0.0,
            "feat_reg":    float(loss_feat.item()),
            "logit_reg":   float(loss_logit.item()),
        }

        ############ 以下是dual-learnable-prompt时期的 forward_backward ############
        # def forward_backward(self, batch):
        #     image, label = self.parse_batch_train(batch)
        #     prec = self.cfg.TRAINER.Caption.PREC
        #     loss_name = str(self.cfg.TRAIN.LOSSFUNC).lower()

        #     # ===== forward =====
        #     # 你当前模型 forward: output_g(=global), output(=local), _, _
        #     output_g, output, *_ = self.model(image)
        #     logits_local  = output         # local branch
        #     logits_global = output_g       # global branch

        #     # ===== label 类型（不同损失的需求）=====
        #     label_float = label.float()    # BCE/ASL/Focal 等
        #     label_long  = label.long()     # CrossEntropy 等

        #     # ===== 每一路的 loss 选择器（返回单路标量 loss）=====
        #     def per_branch_loss(logits):
        #         if loss_name == 'sigmoid':
        #             # 你已有的：归一化后的 BCE
        #             return norm_logits_BCEloss(logits, label_float)
        #         elif loss_name == 'focal':
        #             return sigmoid_focal_loss(logits, label_float)
        #         elif loss_name == 'asl':
        #             return sigmoid_ASL_loss(logits, label_float)
        #         elif loss_name in ('ce', 'cross_entropy'):
        #             return F.cross_entropy(logits, label_long)
        #         elif loss_name in ('soft_ce', 'softcrossentropy', 'soft_cross_entropy'):
        #             return soft_cross_entropy(logits, label)  # 你已有实现，若是软标签就直接用
        #         elif loss_name == 'fewshot':
        #             # 原 fewshot 是两路 BCE 相加；现在改成“各自算 BCE → 交给 combiner”
        #             return norm_logits_BCEloss(logits, label_float)
        #         elif loss_name == 'dualcoop':
        #             # dualcoop 本身是耦合损失，不走 combiner（见下方专用分支）
        #             # 这里返回个占位，实际不会用到
        #             return torch.tensor(0.0, device=logits.device)
        #         else:
        #             # 默认回退到 ASL
        #             return sigmoid_ASL_loss(logits, label_float)

        #     # ===== special: dualcoop 仍用原始耦合形式，不进入 combiner =====
        #     if loss_name == 'dualcoop':
        #         if prec == "amp":
        #             with autocast():
        #                 loss = dualcoop_loss(logits_local, logits_global, label)
        #             self.optim.zero_grad()
        #             self.scaler.scale(loss).backward()
        #             torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        #             self.scaler.step(self.optim)
        #             self.scaler.update()
        #         else:
        #             loss = dualcoop_loss(logits_local, logits_global, label)
        #             self.model_backward_and_update(loss)

        #         return {"loss": float(loss.detach().cpu()), "mode": "dualcoop"}

        #     # ===== 常规路径：两路各算 → loss_combiner 组合 =====
        #     if prec == "amp":
        #         with autocast():
        #             loss_local  = per_branch_loss(logits_local)
        #             loss_global = per_branch_loss(logits_global)
        #             # 交给你之前实现的组合器（EMA 归一化 + ramp-up 等）
        #             loss, dbg = self.loss_combiner(loss_local, loss_global, epoch=self.epoch)
        #         self.optim.zero_grad()
        #         self.scaler.scale(loss).backward()
        #         torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        #         self.scaler.step(self.optim)
        #         self.scaler.update()
        #     else:
        #         loss_local  = per_branch_loss(logits_local)
        #         loss_global = per_branch_loss(logits_global)
        #         loss, dbg = self.loss_combiner(loss_local, loss_global, epoch=self.epoch)
        #         self.model_backward_and_update(loss)

        #     # ===== 记录/返回 =====
        #     loss_summary = {
        #         "loss": float(loss.detach().cpu()),
        #         "loss_local_raw":  float(loss_local.detach().cpu()),
        #         "loss_global_raw": float(loss_global.detach().cpu()),
        #     }
        #     if isinstance(dbg, dict):
        #         loss_summary.update({
        #             "w_eff": dbg.get("w_eff", None),
        #             "ema_main": dbg.get("ema_main", None),
        #             "ema_aux":  dbg.get("ema_aux", None),
        #         })

        #     if (self.batch_idx + 1) == self.num_batches:
        #         self.update_lr()

        #     return loss_summary
        
    def parse_batch_train(self, batch):
        image = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return image, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        # 模型注册名
        names = self.get_model_names()

        # 默认加载 best 模型
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            # 这里直接进入 model 子目录
            model_path = osp.join(directory, "model", model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            ep = checkpoint.get("epoch", "unknown")

            # 如果有不需要加载的 key，可以在这里删掉
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]
            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print(f"Loading weights to {name} from \"{model_path}\" (epoch = {ep})")
            # 容忍缺失/多余 key
            self._models[name].load_state_dict(state_dict, strict=False)
    
    @torch.no_grad()
    def _get_teacher_logits(self, images):
        """
        使用 teacher_visual 计算一张图的
        - teacher_logits_global: 全局 CLS 分支 [B, C]
        - teacher_logits_local : patch 注意力聚合分支 [B, C]（仅 ViT，ResNet 走 conv grid 聚合）

        返回: logits_local_t, logits_global_t
        """
        vis = self.teacher_visual
        text_features = self.model.text_features          # [num_classes, D]

        B = images.size(0)

        # ====== 全局分支（CLS / AttnPool）======
        # 和学生的 _encode_image_global 一致，但用 teacher_visual
        x_global = images.type(next(vis.parameters()).dtype)
        g = vis(x_global)                                 # ViT: CLS; ResNet: AttnPool 输出   [B, D]
        g = F.normalize(g, dim=-1)
        logits_global_t = self.logit_scale_teacher * (g @ text_features.t())   # [B, C]

        # ====== 局部分支 ======
        if hasattr(vis, "transformer"):   # ----- ViT -----
            x = images.type(vis.conv1.weight.dtype)
            x = vis.conv1(x)                                      # [B, C, H, W]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, HW, C]
            cls = vis.class_embedding.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)
            x = torch.cat([cls, x], dim=1)                        # [B, 1+HW, C]
            x = x + vis.positional_embedding.to(x.dtype)
            x = vis.ln_pre(x)
            x = x.permute(1, 0, 2)
            x = vis.transformer(x)
            tokens = x.permute(1, 0, 2)                           # [B, 1+HW, Cvit]

            # 映射到 CLIP 语义空间并归一化
            patches = vis.ln_post(tokens) @ vis.proj              # [B, 1+HW, D]
            patches = F.normalize(patches, dim=-1)                # [B, N, D]

            # teacher 的 patch-level logits
            logits_tok_t = self.logit_scale_teacher * torch.einsum(
                "bnm,cm->bnc", patches, text_features
            )                                                     # [B, N, C]

            # 和学生 local 分支完全一样的注意力聚合
            w_t = torch.softmax(logits_tok_t, dim=1)              # [B, N, C]
            logits_local_t = torch.sum(logits_tok_t * w_t, dim=1) # [B, C]

        else:                          # ----- ResNet -----
            # 和学生 forward 的 ResNet 分支完全对齐
            def stem(inp):
                v = vis
                for conv, bn in [(v.conv1, v.bn1), (v.conv2, v.bn2), (v.conv3, v.bn3)]:
                    inp = v.relu(bn(conv(inp)))
                return v.avgpool(inp)

            v = vis
            x = images.type(v.conv1.weight.dtype)
            x = stem(x)
            x = v.layer1(x); x = v.layer2(x); x = v.layer3(x); x = v.layer4(x)   # [B, C, H, W]

            B, C, H, W = x.shape
            x = x.reshape(B, C, H * W).permute(2, 0, 1)                           # [HW, B, C]

            # 用 attnpool 的 v_proj / c_proj 映射到文本空间
            x = F.linear(x, v.attnpool.v_proj.weight, v.attnpool.v_proj.bias)
            x = F.linear(x, v.attnpool.c_proj.weight, v.attnpool.c_proj.bias)     # [HW, B, D]
            x = F.normalize(x, dim=-1)

            logits_hw_t = self.logit_scale_teacher * (x @ text_features.t())                 # [HW, B, C]
            w_t = torch.softmax(logits_hw_t, dim=0)                               # [HW, B, C]
            logits_local_t = torch.sum(logits_hw_t * w_t, dim=0)                  # [B, C]

        return logits_local_t, logits_global_t,g

@TRAINER_REGISTRY.register()
class ZeroshotCLIP_dense(TrainerX):
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model.to(self.device)
        
        try:
            temp = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
        except:
            print('!! WARNING: Not found template for {}'.format(cfg.DATASET.NAME))
            temp = "a photo of a {}."

        prompts = [temp.format(c.replace("_", " ")) for c in classnames]
        print(f"Prompts: {prompts}")
        prompts = torch.cat([clip.tokenize(p) for p in prompts])
        prompts = prompts.to(self.device)

        with torch.no_grad():
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)         

        self.text_features = text_features
        
        self.clip_model = clip_model

        self.visual_encoder = IntermediateLayerGetter(self.clip_model.visual, {"layer4": "0"})
        self.positional_embedding = self.clip_model.visual.attnpool.positional_embedding[1::]
        self.v_linear_weight = self.clip_model.visual.attnpool.v_proj.weight
        self.v_linear_bias = self.clip_model.visual.attnpool.v_proj.bias
        self.c_linear_weight = self.clip_model.visual.attnpool.c_proj.weight
        self.c_linear_bias = self.clip_model.visual.attnpool.c_proj.bias

        # self.enable_ln_only(self.clip_model)


    def encode_image(self, x):
        def stem(x):
            for conv, bn in [(self.visual_encoder.conv1, self.visual_encoder.bn1), \
                (self.visual_encoder.conv2, self.visual_encoder.bn2), (self.visual_encoder.conv3, self.visual_encoder.bn3)]:
                x = self.visual_encoder.relu(bn(conv(x)))
            x = self.visual_encoder.avgpool(x)
            return x

        x = x.type(self.visual_encoder.conv1.weight.dtype)
        x = stem(x)
        x = self.visual_encoder.layer1(x)
        x = self.visual_encoder.layer2(x)
        x = self.visual_encoder.layer3(x)
        x = self.visual_encoder.layer4(x)
        return x

    def model_inference(self, image):
        image_feat = self.encode_image(image)
        b, c, h, w = image_feat.shape
        x = image_feat.reshape(b, c, h * w).permute(2, 0, 1)

        x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
        x = F.linear(x, self.c_linear_weight, self.c_linear_bias)
        image_features = x
        
        # print("image_features:", image_features.shape)
        # print("text_features (before transpose):", self.text_features.shape)

        image_feature_, _ = self.clip_model.visual.attnpool(image_feat)
        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        image_feature_ = image_feature_ / image_feature_.norm(dim=-1, keepdim=True)

        logit_scale = self.clip_model.logit_scale.exp() # logit_scale = self.clip_model.logit_scale.exp()
        logits_ = logit_scale * image_feature_ @ self.text_features.t()   # B * C,  cls * C, = B * cls
        logits = logit_scale * image_features @ self.text_features.t()    #  HW * B * C,  cls * C,  HW * B * cls
 
        prob_spatial = torch.nn.functional.softmax(logits, dim=0)
        logits = torch.sum(logits * prob_spatial, dim=0)

        return logits_, logits, None, None

    @torch.no_grad()
    def test(self, split=None):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
            print("Do evaluation on {} set".format(split))
        else:
            data_loader = self.test_loader
            print("Do evaluation on test set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            # output = self.model_inference(input)
            output, output_pos, image_features_, text_features_ = self.model_inference(input)
            self.evaluator.process(output, label, output_pos)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = "{}/{}".format(split, k)
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

@TRAINER_REGISTRY.register()
class ZeroshotCLIP_dense_ViT(TrainerX):
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        

        clip_model.to(self.device)

        self.clip_model = clip_model

        # 提取 visual projection 层（从 768 → 512）
        self.image_proj = self.clip_model.visual.proj  # shape: [768, 512]

        try:
            template = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
        except:
            print(f"!! WARNING: Not found template for {cfg.DATASET.NAME}")
            template = "a photo of a {}."

        prompts = [template.format(c.replace("_", " ")) for c in classnames]
        print("Prompts:", prompts)
        prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(self.device)

        with torch.no_grad():
            text_features = self.clip_model.encode_text(prompts)  # [num_classes, C]
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.text_features = text_features  # [num_classes, C]
        # ⭐ 注册模型（名字要跟保存/加载路径里的子目录一致）
        self.register_model("model", self.clip_model) #eval时会找"model"子目录
        # self.enable_ln_only(self.clip_model)

    def encode_image_tokens(self, x):
        visual = self.clip_model.visual
        x = x.type(visual.conv1.weight.dtype)

        # Patch embedding
        x = visual.conv1(x)  # [B, C, H, W]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, C, HW]
        x = x.permute(0, 2, 1)  # [B, HW, C]

        # Add CLS token
        cls_token = visual.class_embedding.to(x.dtype)
        cls_tokens = cls_token.unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)  # [B, 1, C]
        x = torch.cat([cls_tokens, x], dim=1)  # [B, 1+HW, C]

        # Positional encoding
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        # Transformer
        x = x.permute(1, 0, 2)  # [S, B, C]
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)  # [B, S, C]

        return x  # All tokens: [B, N, C]

    # def model_inference(self, image):
    #     token_features = self.encode_image_tokens(image)  # [B, N, 768]

    #     # 使用所有 token 的 mean 作为图像表示（或其它方式）
    #     image_features = token_features.mean(dim=1)  # [B, 768] 这块合理吗？

    #     # 加上 CLIP 的 visual.proj 映射到 512
    #     image_features = image_features @ self.image_proj  # [B, 512] 

    #     # Normalize
    #     image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    #     logit_scale = self.clip_model.logit_scale.exp()
    #     logits = logit_scale * image_features @ self.text_features.t()  # [B, num_classes]

    #     return logits, logits, None, None
    def model_inference(self, image):
        token_features = self.encode_image_tokens(image)  # [B, N, 768], N = 1 + num_patches

        # 保留所有 token（包括 CLS 和 patch）
        all_tokens = token_features  # [B, N, 768]

        cls_token = self.clip_model.visual.ln_post(token_features[:, 0, :])  # [B, 768], CLS token
        patch_tokens = self.clip_model.visual.ln_post(token_features[:, :, :])  # [B, N, 768], CLS token + patch tokens
        
        # 使用 CLS token 作为图像特征
        image_feature_ = cls_token  @ self.image_proj
        image_feature_ = image_feature_ / image_feature_.norm(dim=-1, keepdim=True)  # L2 normalize
        # 使用所有 patch token 作为图像特征
        all_image_features = patch_tokens @ self.image_proj  # [B, N, 512]
        all_image_features = all_image_features / all_image_features.norm(dim=-1, keepdim=True)  # L2 normalize

        image_features = all_image_features[:, :, :].permute(1,0,2)

        logit_scale = self.clip_model.logit_scale.exp() # logit_scale = self.clip_model.logit_scale.exp()
        logits_ = logit_scale * image_feature_ @ self.text_features.t()   # B * C,  cls * C, = B * cls
        logits = logit_scale * image_features @ self.text_features.t()   #  HW * B * C,  cls * C,  HW * B * cls

        prob_spatial = torch.nn.functional.softmax(logits, dim=0)

        logits = torch.sum(logits * prob_spatial, dim=0)

        return logits_, logits, None, None


    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        print("Model names:", self.get_model_names())
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
            print("Do evaluation on {} set".format(split))
        else:
            data_loader = self.test_loader
            print("Do evaluation on test set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            output, output_pos, image_features_, text_features_ = self.model_inference(input)
            self.evaluator.process(output, label, output_pos)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = "{}/{}".format(split, k)
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]
    
    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        # 模型注册名
        names = self.get_model_names()

        # 默认加载 best 模型
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            # 这里直接进入 model 子目录
            model_path = osp.join(directory, "model", model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            ep = checkpoint.get("epoch", "unknown")

            # 如果有不需要加载的 key，可以在这里删掉
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]
            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print(f"Loading weights to {name} from \"{model_path}\" (epoch = {ep})")
            # 容忍缺失/多余 key
            self._models[name].load_state_dict(state_dict, strict=False)

@TRAINER_REGISTRY.register()
class ZeroshotCLIP(TrainerX):
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model.to(self.device)

        # ===== 1. 定义一组固定的 prompt 模板 =====
        # 如果你已有 CUSTOM_TEMPLATES，可以优先用它：
        try:
            base_temp = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
            # 如果自定义的是单个字符串，就转成 list
            if isinstance(base_temp, str):
                templates = [base_temp]
            else:
                # 允许你以后在 CUSTOM_TEMPLATES 里直接写 list
                templates = list(base_temp)
        except:
            print('!! WARNING: Not found template for {}'.format(cfg.DATASET.NAME))
            # 通用 + 偏局部的一小组模板（可以先都打开试试）
            # templates = [
            #     "a photo of a {}",
            #     "a photo of the {}",
            #     "a photo of one {}.",
            #     "a photo of many {}.",
            #     "a picture of a {}",
            #     "a photo of a {} object.",
            #     "a close-up photo of a {}.",
            #     "a cropped photo of a {}.",
            #     "a small {} in the photo.",
            #     "a {} in the scene.",
            # ]
            templates = [
                "a photo of a {}.",
            ]

        # ===== 2. 为每个类、每个模板生成 prompt 列表 =====
        all_prompts = []
        for c in classnames:
            cname = c.replace("_", " ")
            for temp in templates:
                all_prompts.append(temp.format(cname))

        # tokenizer: [C * K, L]
        tokens = torch.cat([clip.tokenize(p) for p in all_prompts]).to(self.device)

        # ===== 3. encode 文本，并按类平均多个模板的 embedding =====
        with torch.no_grad():
            text_embeds = clip_model.encode_text(tokens)              # [C*K, D]
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

        num_classes = len(classnames)
        num_templates = len(templates)
        # reshape 成 [C, K, D]
        text_embeds = text_embeds.view(num_classes, num_templates, -1)
        # 模板平均 → [C, D]
        text_features = text_embeds.mean(dim=1)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # ===== 4. 下面保持你原有的逻辑 =====
        self.model = CLIPImageLNFinetune_fixedPrompt(self.cfg, classnames, clip_model).to(self.device)
        
        self.register_model("model", self.model)

        self.text_features = text_features
        self.clip_model = clip_model

    # def build_model(self):
    #     cfg = self.cfg
    #     classnames = self.dm.dataset.classnames

    #     print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
    #     clip_model = load_clip_to_cpu(cfg)
    #     clip_model.to(self.device)

    #     try:
    #         temp = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
    #     except:
    #         print('!! WARNING: Not found template for {}'.format(cfg.DATASET.NAME))
    #         temp = "a photo of a {}."

    #     prompts = [temp.format(c.replace("_", " ")) for c in classnames]
    #     # print(f"Prompts: {prompts}")
    #     prompts = torch.cat([clip.tokenize(p) for p in prompts])
    #     prompts = prompts.to(self.device)

    #     with torch.no_grad():
    #         text_features = clip_model.encode_text(prompts)
    #         text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    #     self.model = CLIPImageLNFinetune_fixedPrompt(self.cfg, classnames, clip_model).to(self.device)
        
    #     self.register_model("model", self.model)

    #     self.text_features = text_features
    #     self.clip_model = clip_model

    def model_inference(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()

        return logits, None, None

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)
    
@TRAINER_REGISTRY.register()
class ZeroshotCLIP2(ZeroshotCLIP):
    """Prompt ensembling."""

    # templates = IMAGENET_TEMPLATES
    templates = IMAGENET_TEMPLATES_SELECT

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model.to(self.device)

        for params in clip_model.parameters():
            params.requires_grad_(False)

        # add custom-made prompt
        if cfg.DATASET.NAME != "ImageNet":
            self.templates += [CUSTOM_TEMPLATES[cfg.DATASET.NAME]]

        num_temp = len(self.templates)
        print(f"Prompt ensembling (n={num_temp})")

        mean_text_features = 0
        for i, temp in enumerate(self.templates):
            prompts = [temp.format(c.replace("_", " ")) for c in classnames]
            prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(self.device)
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            mean_text_features = mean_text_features + text_features
        mean_text_features = mean_text_features / num_temp
        mean_text_features = mean_text_features / mean_text_features.norm(dim=-1, keepdim=True)

        self.text_features = mean_text_features
        self.clip_model = clip_model

@TRAINER_REGISTRY.register()
class ZeroshotCLIP_dense_Universal(TrainerX):
    """
    通用版：同时支持 CLIP 的 ViT 与 ResNet 视觉编码器。
    - ViT:  CLS 作全局分支；patch tokens 作为局部分支（patch 维注意力加权）。
    - ResNet: attnpool 输出作为全局分支；卷积特征经 attnpool 的 v_proj/c_proj 得到局部分支（与你现有实现一致）。
    """
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model.to(self.device)
        self.clip_model = clip_model

        # 判定 backbone 类型
        visual = self.clip_model.visual
        self.is_vit = hasattr(visual, "transformer")  # ViT 有 transformer；ResNet 没有

        # 处理文本（共享）
        try:
            template = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
        except Exception:
            print(f"!! WARNING: Not found template for {cfg.DATASET.NAME}")
            template = "a photo of a {}."

        prompts = [template.format(c.replace("_", " ")) for c in classnames]
        print("Prompts:", prompts)
        prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(self.device)

        with torch.no_grad():
            text_features = self.clip_model.encode_text(prompts)   # [num_classes, D] (ViT:512 / RN:512)
            text_features = F.normalize(text_features, dim=-1)

        self.text_features = text_features                        # [C, 512]
        self.logit_scale = self.clip_model.logit_scale

        if self.is_vit:
            # ViT：保存投影与 ln_post
            self.image_proj = visual.proj           # [768, 512]
            self.ln_post   = visual.ln_post
        else:
            # ResNet：准备卷积特征抽取与 attnpool 内部权重
            # 与你现有 ZeroshotCLIP_dense 的方式保持一致
            self.visual_encoder = IntermediateLayerGetter(visual, {"layer4": "0"})
            self.v_linear_weight = visual.attnpool.v_proj.weight
            self.v_linear_bias  = visual.attnpool.v_proj.bias
            self.c_linear_weight = visual.attnpool.c_proj.weight
            self.c_linear_bias  = visual.attnpool.c_proj.bias

    # =============== ViT 路径 ===============
    def encode_image_tokens_vit(self, x):
        visual = self.clip_model.visual
        x = x.type(visual.conv1.weight.dtype)

        # patch embedding
        x = visual.conv1(x)                      # [B, C, H, W]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, HW, C]

        # add CLS
        cls = visual.class_embedding.to(x.dtype)
        cls = cls.unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1)  # [B,1,C]
        x = torch.cat([cls, x], dim=1)                              # [B, 1+HW, C]

        # pos + pre LN + transformer
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)                 # [S,B,C]
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)                 # [B,S,C]
        return x                                # [B, 1+HW, 768]

    # =============== ResNet 路径 ===============
    def encode_image_resnet_feats(self, x):
        """与你现有 ResNet 版保持同逻辑：得到 layer4 输出的 conv 特征图"""
        def stem(inp):
            for conv, bn in [(self.visual_encoder.conv1, self.visual_encoder.bn1),
                             (self.visual_encoder.conv2, self.visual_encoder.bn2),
                             (self.visual_encoder.conv3, self.visual_encoder.bn3)]:
                inp = self.visual_encoder.relu(bn(conv(inp)))
            inp = self.visual_encoder.avgpool(inp)
            return inp

        inp = x.type(self.visual_encoder.conv1.weight.dtype)
        inp = stem(inp)
        inp = self.visual_encoder.layer1(inp)
        inp = self.visual_encoder.layer2(inp)
        inp = self.visual_encoder.layer3(inp)
        inp = self.visual_encoder.layer4(inp)   # [B,C,H,W]
        return inp

    # =============== 统一的推理入口 ===============
    def model_inference(self, image):
        if self.is_vit:
            # -------- ViT：全局 + 局部分支 --------
            tokens = self.encode_image_tokens_vit(image)          # [B, N, 768]
            # 全局（原版对齐）：CLS → ln_post → proj → L2 → 相似度
            cls = self.ln_post(tokens[:, 0, :])                   # [B, 768]
            img_global = cls @ self.image_proj                    # [B, 512]
            img_global = F.normalize(img_global, dim=-1)
            logits_global = self.logit_scale.exp() * (img_global @ self.text_features.t())  # [B, C]

            # 局部（仅 patch）：patch_feats proj → L2 → 与文本求相似度 → patch 维 softmax 注意力加权
            patch_feats = tokens[:, :, :]                        # [B, Np, 768]
            patch_feats = self.ln_post(patch_feats)               # 与 CLS 同分布
            patch_proj  = F.normalize(patch_feats @ self.image_proj, dim=-1) # [B, Np, 512]
            text_norm   = self.text_features                      # [C, 512] 已是归一化

            logits_tok = self.logit_scale.exp() * torch.einsum('bnd,cd->bnc', patch_proj, text_norm)  # [B,Np,C]
            weights    = torch.softmax(logits_tok, dim=1)                                             # patch 维
            logits_loc = torch.sum(logits_tok * weights, dim=1)                                       # [B,C]

            # 与 evaluator 的 (mo, gt, mo_aux) 对齐：返回 (local, global, _, _)
            return logits_loc, logits_global, None, None

        else:
            # -------- ResNet：全局 + 局部分支（与你现有实现一致）--------
            image_feat = self.encode_image_resnet_feats(image)         # [B,C,H,W]
            B, C, H, W = image_feat.shape
            x = image_feat.reshape(B, C, H * W).permute(2, 0, 1)       # [HW,B,C]

            # 使用 attnpool 内部投影层得到空间 token 的相似度特征
            x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
            x = F.linear(x, self.c_linear_weight, self.c_linear_bias)  # [HW,B,512]
            image_features = F.normalize(x, dim=-1)                    # [HW,B,512]

            # 全局分支：attnpool 原生输出
            img_global, _ = self.clip_model.visual.attnpool(image_feat)   # [B,512]
            img_global = F.normalize(img_global, dim=-1)

            # 计算相似度
            logits_global = self.logit_scale.exp() * (img_global @ self.text_features.t())    # [B,C]
            logits_hw     = self.logit_scale.exp() * (image_features @ self.text_features.t())# [HW,B,C]

            # 空间注意力（在 HW 维度做 softmax）
            prob_spatial = torch.softmax(logits_hw, dim=0)   # [HW,B,C]
            logits_loc   = torch.sum(logits_hw * prob_spatial, dim=0)  # [B,C]

            return logits_loc, logits_global, None, None

    # =============== 打印结构（辅助） ===============
    def print_visual(self):
        """打印视觉编码器结构，便于确认当前 backbone 与层级"""
        print(self.clip_model.visual)

    # =============== 常规 test ===============
    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
            print("Do evaluation on {} set".format(split))
        else:
            data_loader = self.test_loader
            print("Do evaluation on test set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            inp, label = self.parse_batch_test(batch)
            out_local, out_global, _, _ = self.model_inference(inp)
            # evaluator 接口：mo=local（主分支），mo_aux=global（辅助）
            self.evaluator.process(out_local, label, out_global)

        results = self.evaluator.evaluate()
        for k, v in results.items():
            tag = "{}/{}".format(split, k)
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

class AdaptiveWeightedLoss(nn.Module):
    """
    通用主/辅损失组合器：
      L_total = (L_main / ema_main) + w_eff * (L_aux / ema_aux)
    其中 w_eff = base_weight * ramp(progress)；progress = epoch / ramp_epochs。
    """
    def __init__(self, base_weight=0.3, ramp_epochs=5, ema_beta=0.98, eps=1e-6):
        super().__init__()
        self.base_weight = base_weight
        self.ramp_epochs = ramp_epochs
        self.ema_beta = ema_beta
        self.eps = eps
        # 用 buffer 保存状态（随 to(device) 走，不参与梯度）
        self.register_buffer("ema_main", torch.tensor(1.0))
        self.register_buffer("ema_aux",  torch.tensor(1.0))

    @torch.no_grad()
    def _update_ema(self, val, ema_name):
        ema = getattr(self, ema_name)
        ema.mul_(self.ema_beta).add_(float(val) * (1.0 - self.ema_beta))

    def forward(self, loss_main, loss_aux, epoch:int):
        # 更新 EMA（detach，避免梯度）
        self._update_ema(loss_main.detach(), "ema_main")
        self._update_ema(loss_aux.detach(),  "ema_aux")

        # ramp-up（线性，可自行改成余弦/指数）
        progress = 1.0 if self.ramp_epochs <= 0 else min(1.0, max(0.0, float(epoch) / float(self.ramp_epochs)))
        w_eff = self.base_weight * progress

        loss = (loss_main / (self.ema_main + self.eps)) + w_eff * (loss_aux / (self.ema_aux + self.eps))
        return loss, {"w_eff": float(w_eff), "ema_main": float(self.ema_main), "ema_aux": float(self.ema_aux)}