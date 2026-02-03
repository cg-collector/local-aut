import os.path as osp
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from .utils import (
    ranking_loss, soft_cross_entropy, softmax_sigmoid_BCEloss,
    norm_logits_BCEloss, sigmoid_focal_loss, sigmoid_ASL_loss, dualcoop_loss, build_vfm
)
# 如果你后来不再用 IntermediateLayerGetter、compute_accuracy，可以删掉它们


from datasets.declip_collate import declip_collate


import torchvision.transforms as T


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

class CLIPImageLNFinetune_fixedPrompt(nn.Module):
    """
    LN 微调 + 固定模版 prompt
    - 不使用 PromptLearner，直接用固定模板生成 text_features
    - forward 返回 (logits_local, logits_global)
    """
    def __init__(self, cfg, classnames, clip_model, last_k_vit: int =4, resnet_stage: str = "layer4"):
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
            # ResNet：保留 stage BN/LN 可训练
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

    @torch.no_grad()
    def encode_image(self, image, normalize=True):
        """
        用于 DeCLIP teacher & student 的 'crop -> CLS' 编码接口
        输入:
            image: [B,3,H,W] (任意局部裁剪 or 全图)
        输出:
            feats: [B, D] 归一化后的全局向量 (或者未归一化, 可选)
        """
        g = self._encode_image_global(image)  # 已经做过 F.normalize(...)

        if not normalize:
            # _encode_image_global 里已经 normalize 了
            # 如果用户想拿未归一化版本，就重新跑一遍不归一化流程
            vis = self.visual
            x = vis(image.type(vis.conv1.weight.dtype) if hasattr(vis, "conv1") else image.type(self.dtype))
            # x 现在是 CLIP visual 的输出 (通常已经是 projection 后的全局向量)
            return x  # 不做 normalize
        return g


    def encode_pseudo_boxes(self, images, normed_boxes_list, normalize=True, mode=None):
        """
        images: [B,3,H,W]
        normed_boxes_list: list of [Ni,4] ，每张图一堆 boxes，坐标是相对于图像的 'normalized' 坐标(0~1)
        返回:
        box_features: cat over batch of [sum(Ni), D]
        context_feats: (可以先返回None; 这是给 context distill 用的)
        """
        box_features = []
        for b, boxes in enumerate(normed_boxes_list):
            # 反归一化到像素坐标:
            B_, C_, H, W = images.shape
            boxes_abs = boxes.clone()
            boxes_abs[:, 0] *= W
            boxes_abs[:, 1] *= H
            boxes_abs[:, 2] *= W
            boxes_abs[:, 3] *= H

            # 对这张图跑 dense token / feature map
            if self.is_vit:
                tokens = self._encode_image_tokens_vit(images[b:b+1])     # [1, 1+HW, Cvit]
                patches = self.vit_ln_post(tokens) @ self.vit_proj        # [1, 1+HW, D]
                patches = F.normalize(patches, dim=-1)                    # [1, 1+HW, D]
                patches_no_cls = patches[:,1:,:]                          # [1, HW, D]
                # reshape成 [Hf, Wf, D]
                HW = patches_no_cls.shape[1]
                h_f = int(HW**0.5)
                w_f = h_f
                patch_grid = patches_no_cls.view(1, h_f, w_f, -1).squeeze(0)  # [h_f, w_f, D]

                # 对每个box做池化
                for (x1,y1,x2,y2) in boxes_abs:
                    fx1 = int((x1 / W) * w_f)
                    fy1 = int((y1 / H) * h_f)
                    fx2 = int((x2 / W) * w_f) + 1
                    fy2 = int((y2 / H) * h_f) + 1
                    fx1 = max(fx1,0); fy1=max(fy1,0)
                    fx2 = min(fx2,w_f); fy2=min(fy2,h_f)
                    if fx1>=fx2 or fy1>=fy2:
                        continue
                    region = patch_grid[fy1:fy2, fx1:fx2, :]  # [rh,rw,D]
                    pooled = region.mean(dim=(0,1))           # [D]
                    box_features.append(pooled)
            else:
                # ResNet分支：用 _encode_image_feats_resnet + 线性投影，和你 logits_local 里那段一致
                feat_map = self._encode_image_feats_resnet(images[b:b+1])[0] # [C,Hf,Wf]
                C_f, Hf, Wf = feat_map.shape
                x = feat_map.reshape(C_f, Hf*Wf).transpose(0,1) # [Hf*Wf, C_f]
                # 映射到 CLIP 语义空间
                x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
                x = F.linear(x, self.c_linear_weight, self.c_linear_bias)  # [Hf*Wf, D]
                x = F.normalize(x, dim=-1)
                dense_grid = x.view(Hf, Wf, -1)  # [Hf,Wf,D]

                for (x1,y1,x2,y2) in boxes_abs:
                    fx1 = int((x1 / W) * Wf); fy1 = int((y1 / H) * Hf)
                    fx2 = int((x2 / W) * Wf) + 1; fy2 = int((y2 / H) * Hf) + 1
                    fx1 = max(fx1,0); fy1=max(fy1,0)
                    fx2 = min(fx2,Wf); fy2=min(fy2,Hf)
                    if fx1>=fx2 or fy1>=fy2:
                        continue
                    region = dense_grid[fy1:fy2, fx1:fx2, :]   # [rh,rw,D]
                    pooled = region.mean(dim=(0,1))            # [D]
                    box_features.append(pooled)

        if len(box_features)==0:
            box_features = torch.zeros(0, self.text_features.shape[1], device=images.device, dtype=images.dtype)
        else:
            box_features = torch.stack(box_features, dim=0)

        if normalize:
            box_features = F.normalize(box_features, dim=-1)

        context_feats = None  # 先不做context蒸馏
        return box_features, context_feats

    @torch.no_grad()
    def encode_pseudo_boxes_return_tokens(self, images, normed_boxes_list, normalize=True):
        """
        返回:
        box_features: [R, D] 每个 ROI 平均池化后的特征
        patch_tokens_per_box: list of Tensor([N_i, D]) 每个 ROI 区域内所有 patch 的特征
        """
        box_features = []
        patch_tokens_per_box = []

        B, C, H, W = images.shape

        for b, boxes in enumerate(normed_boxes_list):
            if boxes.numel() == 0:
                continue

            # ---- 反归一化 box 坐标到像素尺度 ----
            boxes_abs = boxes.clone()
            boxes_abs[:, 0] *= W
            boxes_abs[:, 1] *= H
            boxes_abs[:, 2] *= W
            boxes_abs[:, 3] *= H

            # ---- ViT backbone ----
            if self.is_vit:
                tokens = self._encode_image_tokens_vit(images[b:b+1])     # [1, 1+HW, Cvit]
                patches = self.vit_ln_post(tokens) @ self.vit_proj        # [1, 1+HW, D]
                patches = F.normalize(patches, dim=-1)
                patches_no_cls = patches[:, 1:, :]                        # [1, HW, D]
                HW = patches_no_cls.shape[1]
                h_f = int(HW ** 0.5)
                w_f = h_f
                patch_grid = patches_no_cls.view(1, h_f, w_f, -1).squeeze(0)  # [h_f, w_f, D]

                # ---- 遍历每个 box ----
                for (x1, y1, x2, y2) in boxes_abs:
                    fx1 = int((x1 / W) * w_f)
                    fy1 = int((y1 / H) * h_f)
                    fx2 = int((x2 / W) * w_f) + 1
                    fy2 = int((y2 / H) * h_f) + 1

                    fx1, fy1 = max(fx1, 0), max(fy1, 0)
                    fx2, fy2 = min(fx2, w_f), min(fy2, h_f)

                    if fx1 >= fx2 or fy1 >= fy2:
                        continue

                    region = patch_grid[fy1:fy2, fx1:fx2, :]  # [rh, rw, D]
                    region_tokens = region.reshape(-1, region.shape[-1])

                    pooled = region_tokens.mean(dim=0)                    # [D]
                    box_features.append(pooled)
                    patch_tokens_per_box.append(region_tokens)

            # ---- ResNet backbone ----
            else:
                feat_map = self._encode_image_feats_resnet(images[b:b+1])[0]  # [C, Hf, Wf]
                C_f, Hf, Wf = feat_map.shape

                x = feat_map.reshape(C_f, Hf * Wf).transpose(0, 1)  # [Hf*Wf, C_f]
                x = F.linear(x, self.v_linear_weight, self.v_linear_bias)
                x = F.linear(x, self.c_linear_weight, self.c_linear_bias)  # [Hf*Wf, D]
                x = F.normalize(x, dim=-1)
                dense_grid = x.view(Hf, Wf, -1)

                for (x1, y1, x2, y2) in boxes_abs:
                    fx1 = int((x1 / W) * Wf)
                    fy1 = int((y1 / H) * Hf)
                    fx2 = int((x2 / W) * Wf) + 1
                    fy2 = int((y2 / H) * Hf) + 1

                    fx1, fy1 = max(fx1, 0), max(fy1, 0)
                    fx2, fy2 = min(fx2, Wf), min(fy2, Hf)

                    if fx1 >= fx2 or fy1 >= fy2:
                        continue

                    region = dense_grid[fy1:fy2, fx1:fx2, :]  # [rh, rw, D]
                    region_tokens = region.reshape(-1, region.shape[-1])
                    pooled = region_tokens.mean(dim=0)
                    box_features.append(pooled)
                    patch_tokens_per_box.append(region_tokens)

        # ---- 合并所有 box ----
        if len(box_features) == 0:
            box_features = torch.zeros(0, self.text_features.shape[1], device=images.device, dtype=images.dtype)
        else:
            box_features = torch.stack(box_features, dim=0)

        if normalize:
            box_features = F.normalize(box_features, dim=-1)

        return box_features, patch_tokens_per_box


@TRAINER_REGISTRY.register()
class ZeroshotCLIP_distill(TrainerX):
    def _build_crop_transform(self, cfg):
        # 老师看的局部 crop -> 一般同样是 CLIP 标准 224 transform
        return T.Compose([
            T.Resize((224,224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            )])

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
            if evaluator_type in ["classification", "softmax", "ce", "single"]:
                # 单标签任务：主用 global，local 作为可选辅通道交给 Classification
                # （Classification 内部会根据 cfg.TEST.EVALUATOR_ACT 选择主/辅/融合）
                self.evaluator.process(logits_global, label, mo_aux=logits_local)
            else:
                # 多标签任务：主用 local，global 可选作为辅助（当前版本忽略）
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
        self.lambda_region = getattr(self.cfg.TRAIN, "LAMBDA_REGION", 1)

        # 从配置文件读取 GLOBAL_LOCAL_RATIO，设置默认值为 [1, 1]
        self.global_local_ratio = getattr(self.cfg.TRAIN, "GLOBAL_LOCAL_RATIO", [1, 1])

        self.vfm_model = build_vfm("dinov2-B")
        self.vfm_model = self.vfm_model.to(self.device)
        print(any(p.requires_grad for p in self.teacher_visual.parameters()))

    def build_data_loader(self):
        """
        新版：
        1. 用 DataManager(cfg) 拿标准 loader（val/test 继续用这个，不动）
        2. 用 adapter.build_records_from_dataset() 把当前数据集转成统一 records
        3. 用 RegionDistillDataset(records, ...) 构建蒸馏训练集
        4. 覆盖 self.train_loader_x，让训练走蒸馏batch
        """
        from torch.utils.data import DataLoader
        import torchvision.transforms as T

        from dassl.data import DataManager

        # 你自己写好的模块：
        # - adapter.build_records_from_dataset
        # - RegionDistillDataset
        from datasets.adapter import build_records_from_dataset
        from datasets.distill_dataset import RegionDistillDataset
        from datasets.declip_collate import declip_collate

        cfg = self.cfg

        # -------- 1. DataManager: 保留标准 val/test loader --------
        dm = DataManager(cfg)

        # 这些字段和 SimpleTrainer.build_data_loader() 一致
        self.train_loader_x      = dm.train_loader_x    # 下面会覆盖
        self.train_loader_u      = dm.train_loader_u
        self.val_loader          = dm.val_loader        # 验证/评测继续用它
        self.test_loader         = dm.test_loader       # 测试也继续用它
        self.num_classes         = dm.num_classes
        self.num_source_domains  = dm.num_source_domains
        self.lab2cname           = dm.lab2cname
        self.dm                  = dm  # build_model() 会用到 dm.dataset.classnames

        # -------- 2. 通过 adapter 生成通用 records --------
        # adapter 需要 dataset 本体( dm.dataset ) + 数据集名(cfg.DATASET.NAME)
        records, num_classes, classnames, choices, box_templates = build_records_from_dataset(
            dm.dataset, cfg.DATASET.NAME
        )

        # 安全检查：类别数应该和 DataManager 一致
        assert num_classes == self.num_classes, \
            f"[distill] 类别数不一致: adapter {num_classes} vs dm {self.num_classes}"

        # -------- 3. 定义 student / crop transform（给 RegionDistillDataset 用）--------
        student_tfm = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])
        crop_tfm = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

        # -------- 4. 构建蒸馏训练集 + loader --------
        distill_dataset = RegionDistillDataset(
            records=records,
            num_classes=num_classes,
            student_transform=student_tfm,
            crop_transform=crop_tfm,
            max_anns=20,
            crop_scale=1.0,
            choices=choices,
            box_templates=box_templates,
        )

        distill_loader = DataLoader(
            distill_dataset,
            batch_size=cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.DATALOADER.NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
            collate_fn=declip_collate,
        )

        # 用蒸馏 loader 覆盖 train_loader_x，训练循环会用这个
        self.train_loader_x = distill_loader
    def parse_batch_train(self, batch):
        """
        dataloader 需要提供:
        batch["img"]            # [B,3,H,W] 原图
        batch["label"]          # [B,num_classes] 多标签 0/1
        batch["boxes"]          # list(len=B) of FloatTensor[Ni,4] in [0,1]  (normed xyxy)
        batch["crops"]          # list(len=B) of FloatTensor[Ni,3,h,w] OR 直接 cat 后的 Tensor[sumNi,3,h,w]
        batch["proxy_image"]    # Tensor[B,3,H,W] or whatever，先占位，不参与loss

        返回:
        image, label, normed_boxes_list, image_crops_cat, proxy_image
        """
        image = batch["img"].to(self.device)               # [B,3,H,W]
        label = batch["label"].to(self.device).float()     # [B,C] -> float for BCE/ASL

        normed_boxes_list = [b.to(self.device) for b in batch["boxes"]]

        # 处理 crops:
        crops_field = batch["crops"]
        if isinstance(crops_field, list):
            # list of [Ni,3,h,w] -> cat
            crops_cat = torch.cat([c.to(self.device) for c in crops_field], dim=0) if len(crops_field)>0 else \
                        torch.zeros(0, 3, image.shape[2], image.shape[3], device=self.device, dtype=image.dtype)
        else:
            # already a tensor [sumNi,3,h,w]
            crops_cat = crops_field.to(self.device)

        proxy_image = batch.get("proxy_image", None)
        if proxy_image is not None:
            proxy_image = proxy_image.to(self.device)

        return image, label, normed_boxes_list, crops_cat, proxy_image
    
    
    # def parse_batch_train(self, batch):
    #         image = batch["img"].to(self.device)
    #         label = batch["label"].to(self.device)
    #         return image, label

    def forward_backward(self, batch):
        cfg = self.cfg
        prec = cfg.TRAINER.Caption.PREC#
        #----------------------------临时回退（回退结束需要把上面函数的注释一并恢复）------------------------------------
        # ------- 准备数据 -------
        images, labels, normed_boxes_list, image_crops_cat, proxy_image = self.parse_batch_train(batch)
        images = images.to(self.device)
        labels = labels.to(self.device).float()  # [B, C] 多标签 0/1

        self.model.train()
        self.optim.zero_grad(set_to_none=True)
        #----------------------------临时回退------------------------------------
        # ------- 准备数据 -------
        # images, labels = self.parse_batch_train(batch)
        # images = images.to(self.device)
        # labels = labels.to(self.device).float()  # [B, C] 多标签 0/1

        loss_name = cfg.TRAIN.LOSSFUNC
        w_global, w_local = self.global_local_ratio  # e.g. (0.5, 0.5) 或类似

        # 一些超参：teacher 温度 & sup 中 teacher/label 的混合比例
        T = getattr(cfg.TRAIN, "TEACHER_T", 4.0)                 # soft label 温度
        alpha = getattr(cfg.TRAIN, "ALPHA_TEACHER", 0.2)         # teacher vs label 权重，0.5 表示各一半

        def bce(logit,label):
            return norm_logits_BCEloss(logit,label) 
        
        # =========================================================
        # AMP 分支（如果你用的是 fp32，可以不管这里）
        # =========================================================
        if prec == "amp":
            with autocast():
                # ------- student 前向：得到 local/global logits -------
                logits_local, logits_global = self.model(images)

                # ------- teacher：local/global logits -> soft targets -------
                with torch.no_grad():
                    logits_local_t, logits_global_t = self._get_teacher_logits(images)
                    soft_targets_local  = torch.sigmoid(logits_local_t)
                    soft_targets_global = torch.sigmoid(logits_global_t)

                # ------- supervised：标签 + teacher 混合 -------
                loss_local_label    = bce(logits_local,  labels)
                loss_local_distill  = bce(logits_local,  soft_targets_local)
                loss_global_label   = bce(logits_global, labels)
                loss_global_distill = bce(logits_global, soft_targets_global)

                sup_local  = alpha * loss_local_distill  + (1 - alpha) * loss_local_label
                sup_global = alpha * loss_global_distill + (1 - alpha) * loss_global_label
                sup_loss   = w_local * sup_local + w_global * sup_global

                # ------- content / context 蒸馏 -------
                loss_content = self._compute_decliplike_loss_content(
                    images, normed_boxes_list, image_crops_cat
                )

                with torch.no_grad():
                    t_ctx, Ht, Wt = self._get_teacher_context_similarity(proxy_image)
                s_ctx = self._get_student_context_similarity(images, Ht, Wt)
                loss_context = (t_ctx - s_ctx).pow(2).mean()

                # ------- loss 组合 -------
                lambda_sup     = getattr(cfg.TRAIN, "LAMBDA_SUP", 1.0)
                lambda_content = getattr(cfg.TRAIN, "LAMBDA_CONTENT", 0.5)
                lambda_context = getattr(cfg.TRAIN, "LAMBDA_CONTEXT", 0.1)

                total_loss = (
                    lambda_sup * sup_loss
                    + lambda_content * loss_content
                    + lambda_context * loss_context
                )

            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()

        # =========================================================
        # FP32 分支：我们主要关心的是这里
        # =========================================================
        else:
            # ------- student 前向：得到 local/global logits -------
            logits_local, logits_global = self.model(images)

            # ------- teacher：local/global logits -> soft targets -------
            with torch.no_grad():
                logits_local_t, logits_global_t = self._get_teacher_logits(images)
                soft_targets_local  = torch.sigmoid(logits_local_t)
                soft_targets_global = torch.sigmoid(logits_global_t)

            # ------- supervised：标签 + teacher 混合 -------
            # local 分支
            loss_local_label    = bce(logits_local,  labels)
            loss_local_distill  = bce(logits_local,  soft_targets_local)
            sup_local = alpha * loss_local_distill + (1 - alpha) * loss_local_label

            # global 分支
            loss_global_label   = bce(logits_global, labels)
            loss_global_distill = bce(logits_global, soft_targets_global)
            sup_global = alpha * loss_global_distill + (1 - alpha) * loss_global_label

            # local 为主，global 为辅
            sup_loss = w_local * sup_local + w_global * sup_global

            # ------- loss 组合（分类主，dense 正则副） -------
            lambda_sup     = getattr(cfg.TRAIN, "LAMBDA_SUP", 1.0)
            lambda_content = getattr(cfg.TRAIN, "LAMBDA_CONTENT", 0.0)
            lambda_context = getattr(cfg.TRAIN, "LAMBDA_CONTEXT", 0.1)


            if lambda_content == 0.0:
                total_loss = lambda_sup * sup_loss
                total_loss.backward()
                self.optim.step()

                # ------- 日志输出 -------
                loss_summary = {
                    "loss": total_loss.item(),
                    "sup_loss": sup_loss.item(),
                    "sup_local": sup_local.item(),
                    "sup_global": sup_global.item()
                }    
                return loss_summary
            # ------- content / context 蒸馏 -------
            loss_content = self._compute_decliplike_loss_content(
                images, normed_boxes_list, image_crops_cat
            )

            with torch.no_grad():
                t_ctx, Ht, Wt = self._get_teacher_context_similarity(proxy_image)
            s_ctx = self._get_student_context_similarity(images, Ht, Wt)
            loss_context = (t_ctx - s_ctx).pow(2).mean()

            total_loss = (
                lambda_sup * sup_loss
                + lambda_content * loss_content
                + lambda_context * loss_context
            )

            total_loss.backward()
            self.optim.step()

        # ------- 日志输出 -------
        loss_summary = {
            "loss": total_loss.item(),
            "sup_loss": sup_loss.item(),
            "sup_local": sup_local.item(),
            "sup_global": sup_global.item(),
            "loss_content": loss_content.item(),
            "loss_context": loss_context.item(),
        }
        return loss_summary


    # def forward_backward(self, batch):
    #     """
    #     训练一步：
    #     1. 取 batch
    #     2. 学生前向 -> local/global logits
    #     3. 监督多标签损失 (local 作为 main, global 作为 aux)
    #     4. DeCLIP content distill 损失
    #     5. 合成总损失
    #     6. 反传 + 优化
    #     7. EMA 更新 teacher
    #     8. lr scheduler step at epoch end (保持你原逻辑)

    #     返回:
    #         dict(loss=..., sup_loss=..., loss_content=...)
    #     """
    #     prec = self.cfg.TRAINER.Caption.PREC
    #     loss_name = str(self.cfg.TRAIN.LOSSFUNC).lower()
    #     global_local_ratio = self.cfg.TRAIN.GLOBAL_LOCAL_RATIO  # 从配置文件读取权重比例
    #     weight_global, weight_local = global_local_ratio
    #     weight_aux = 1.0  # 你原来写的 weight = 1
    #     lambda_region = self.lambda_region

    #     # ---------- parse batch ----------
    #     (
    #         images,          # [B,3,H,W]
    #         labels,          # [B,C] float
    #         normed_boxes_list,
    #         image_crops_cat, # [R,3,h,w]
    #         proxy_image      # unused for now
    #     ) = self.parse_batch_train(batch)
    #     logits_local, logits_global = self.model(images)

    #     # 利用冻结的image encoder作为teacher，计算 soft target
    #     # ---------------------------------------
    #     with torch.no_grad():
    #         logits_local_t, logits_global_t = self._get_teacher_logits(images)
    #         T = 4.0  # 温度系数
    #         soft_targets_local  = torch.sigmoid(logits_local_t / T)
    #         soft_targets_global = torch.sigmoid(logits_global_t/ T)
    #     # ---------- helper for supervised branch loss ----------
    #     def per_branch_loss(logits, gt):
    #         if loss_name == 'sigmoid':
    #             return norm_logits_BCEloss(logits, gt)
    #         elif loss_name == 'rank':
    #             return ranking_loss(logits, gt)
    #         else:
    #             # 默认 ASL
    #             return sigmoid_ASL_loss(logits, gt)

        
    #     # ---------- forward student (main model) ----------
    #     if prec == "amp":
    #         with autocast():
    #             sup_main = per_branch_loss(logits_local, soft_targets)
    #             sup_aux  = per_branch_loss(logits_global, soft_targets)
    #             sup_loss = sup_main + weight_aux * sup_aux

    #             # Content distillation
    #             loss_content = self._compute_decliplike_loss_content(
    #                 images, normed_boxes_list, image_crops_cat
    #             )

    #             #loss的组合
    #             # total_loss = sup_loss + lambda_region * loss_content 初始简单相加

    #             # 初始化时刻记录各loss平均值
    #             running_sup = sup_loss.item()
    #             running_content = loss_content.item()

    #         # ---------- backward + step with GradScaler ----------
    #         self.optim.zero_grad(set_to_none=True)
    #         self.scaler.scale(total_loss).backward()
    #         self.scaler.step(self.optim)
    #         self.scaler.update()

    #     else:
    #         # 计算局部和全局损失
    #         sup_local  = norm_logits_BCEloss(logits_local,  soft_targets_local)
    #         sup_global = norm_logits_BCEloss(logits_global, soft_targets_global)
    #         sup_loss   = weight_local * sup_local + weight_global * sup_global
    #         # print("sup_local raw:", float(sup_local), "sup_global raw:", float(sup_global))

    #         # Content distillation
    #         loss_content = self._compute_decliplike_loss_content(
    #             images, normed_boxes_list, image_crops_cat
    #         )

    #         # Context distillation
    #         loss_context = images.new_tensor(0.0)
    #         with torch.no_grad():
    #             t_ctx, Ht, Wt = self._get_teacher_context_similarity(proxy_image)
    #             s_ctx = self._get_student_context_similarity(images, Ht, Wt)
    #             loss_context = (t_ctx - s_ctx).pow(2).mean()

    #         # 初始化时刻记录各loss平均值
    #         running_sup = sup_loss.item()
    #         running_content = loss_content.item()

    #         # # 自适应权重
    #         # lambda_region = running_sup / (running_content + 1e-8) * 0.1

    #         lambda_sup = getattr(self.cfg.TRAIN, "LAMBDA_SUP", 0.0)  # 监督分支
    #         lambda_content = getattr(self.cfg.TRAIN, "LAMBDA_CONTENT", 1.0)  # content分支
    #         lambda_context = getattr(self.cfg.TRAIN, "LAMBDA_CONTEXT", 0.2)  # context分支
    #         total_loss = lambda_sup * sup_loss + lambda_content * loss_content + loss_context * lambda_context

    #         # 标准反传
    #         self.optim.zero_grad(set_to_none=True)
    #         total_loss.backward()
    #         self.optim.step()
    #     # ---------- Scheduler per-epoch hook ----------
    #     if (self.batch_idx + 1) == self.num_batches:
    #         self.update_lr()

        
    #     return {
    #         "loss": total_loss.item(),
    #         "sup_loss": sup_loss.item(),
    #         "sup_local": sup_local.item(),
    #         "sup_global": sup_global.item(),
    #         "loss_content": loss_content.item() if isinstance(loss_content, torch.Tensor) else float(loss_content),
    #         "loss_context": loss_context.item() if isinstance(loss_context, torch.Tensor) else float(loss_context)
    #     }

    # declip原文复现版本
    def _compute_decliplike_loss_content(self, images, normed_boxes_list, image_crops_cat):
        student_roi_all, patch_tokens_all = self.model.encode_pseudo_boxes_return_tokens(images, normed_boxes_list)
        
        teacher_crop = self.teacher_visual(image_crops_cat)
        teacher_crop = F.normalize(teacher_crop, dim=-1)
        
        refined_roi_list = []
        for f_s, f_t in zip(patch_tokens_all, teacher_crop):  # f_s: [N,D], f_t: [D]
            f_s = F.normalize(f_s, dim=-1)
            f_t = F.normalize(f_t, dim=-1)
            sim = torch.matmul(f_s, f_t)                # [N]
            weights = F.softmax(sim, dim=0)             # [N]
            f_s_bar = torch.sum(weights.unsqueeze(-1) * f_s, dim=0)  # [D]
            refined_roi_list.append(f_s_bar)

        student_refined = torch.stack(refined_roi_list, dim=0)       # [R,D]
        cos_sim = (student_refined * teacher_crop).sum(-1)
        loss_content = 1 - cos_sim.mean()
        return loss_content

    @torch.no_grad()
    def _get_teacher_context_similarity(self, proxy_image):
        """
        proxy_image: [B,3,H*,W*]（你已按 392*392 构建）
        返回: sim[B, HW, HW], H, W  —— 与 DeCLIP 一致
        """
        feat_map = self.vfm_model.get_intermediate_layers(proxy_image, reshape=True)[0]  # [B,C,H,W]
        H, W = feat_map.shape[-2:]
        f = F.normalize(feat_map.flatten(2), dim=1).to(torch.float32)                    # [B,C,HW]
        sim = torch.einsum("bcm,bcn->bmn", f, f)                                         # [B,HW,HW]
        return sim, H, W

    def _get_student_context_similarity(self, images, teacher_h, teacher_w):
        """
        直接从当前学生模型提取整图密集特征并对齐到教师网格，返回自相似矩阵。
        不额外依赖外部 context 参数，尽量少改动现有代码。
        """
        if self.model.is_vit:
            # tokens: [B,1+HW,Cvit] -> 映射到文本空间后去掉CLS -> [B,HW,D]
            tokens = self.model._encode_image_tokens_vit(images)                          # [B,1+HW,Cvit]
            patches = self.model.vit_ln_post(tokens) @ self.model.vit_proj               # [B,1+HW,D]
            patches = patches[:, 1:, :]                                                  # 去 CLS
            B, HW, D = patches.shape
            n = int(HW ** 0.5)
            grid = patches.view(B, n, n, D).permute(0, 3, 1, 2)                          # [B,D,h,w]
        else:
            # ResNet: conv4 -> 两层线性映射到文本空间 D
            fmap = self.model._encode_image_feats_resnet(images)                          # [B,C,Hf,Wf]
            B, C, Hf, Wf = fmap.shape
            x = fmap.flatten(2).permute(0, 2, 1)                                          # [B,HW,C]
            x = F.linear(x, self.model.v_linear_weight, self.model.v_linear_bias)
            x = F.linear(x, self.model.c_linear_weight, self.model.c_linear_bias)        # [B,HW,D]
            grid = x.view(B, Hf, Wf, -1).permute(0, 3, 1, 2)                              # [B,D,Hf,Wf]

        # 网格对齐到教师
        if (grid.shape[-2], grid.shape[-1]) != (teacher_h, teacher_w):
            grid = F.interpolate(grid, size=(teacher_h, teacher_w), mode="bilinear", align_corners=False)

        g = F.normalize(grid.flatten(2), dim=1).to(torch.float32)                         # [B,D,HW]
        sim = torch.einsum("bcm,bcn->bmn", g, g)                                          # [B,HW,HW]
        return sim        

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

        return logits_local_t, logits_global_t
    