# -*- coding: utf-8 -*-
# Full file: Image2Reverb + ASTModel + RoomEncoder + (Fusion-before) InfoNCE (CLIP/ImageBind style)
# 修复点：
# 1) AMP/16-bit 下统一输入 dtype = next(self.parameters()).dtype
# 2) InfoNCE 强制 fp32 + autocast(enabled=False) 计算，避免 Half/Float 不匹配
# 3) torch.randn 噪声使用 fused_f.dtype
# 4) 不改变 365 维度（所有投影/对齐/融合仍为 365）

import os
import json
import numpy
import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision
import pyroomacoustics

import numpy as np
from torch.cuda.amp import autocast
import wget

from image2reverb.networks import Encoder, Generator, Discriminator, SpeechEncoder
from image2reverb.stft import STFT
from image2reverb.mel import LogMel
from image2reverb.util import compare_t60
from image2reverb.MLP import MultimodalFusionMLP
from scripts.aaaccc import compute_spect_energy_decay_losses
from image2reverb.reflection import generate_reflection_maps_from_tensor
from image2reverb.reflection_vit import ReflectionViT,ReflectionEncoder365

os.environ['TORCH_HOME'] = '../../pretrained_models'
import timm
from timm.models.layers import to_2tuple, trunc_normal_

# ===========================
# Hyperparameters
# ===========================
G_LR = 4e-4
D_LR = 2e-4
ENC_LR = 1e-5
ADAM_BETA = (0.0, 0.99)
ADAM_EPS = 1e-8
LAMBDA = 100


# ===========================
# ASTModel
# ===========================
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class ASTModel(nn.Module):
    """
    输出 365 维（label_dim=365）
    """
    def __init__(
        self,
        label_dim=365,
        fstride=10,
        tstride=10,
        input_fdim=128,
        input_tdim=256,
        imagenet_pretrain=True,
        audioset_pretrain=False,
        model_size='base384',
        verbose=True
    ):
        super(ASTModel, self).__init__()
        assert timm.__version__ == '0.4.5', 'Please use timm == 0.4.5, the code might not be compatible with newer versions.'

        if verbose:
            print('---------------AST Model Summary---------------')
            print('ImageNet pretraining: {:s}, AudioSet pretraining: {:s}'.format(str(imagenet_pretrain), str(audioset_pretrain)))

        timm.models.vision_transformer.PatchEmbed = PatchEmbed

        if audioset_pretrain is False:
            if model_size == 'tiny224':
                self.v = timm.create_model('vit_deit_tiny_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'small224':
                self.v = timm.create_model('vit_deit_small_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'base224':
                self.v = timm.create_model('vit_deit_base_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'base384':
                self.v = timm.create_model('vit_deit_base_distilled_patch16_384', pretrained=imagenet_pretrain)
            else:
                raise Exception('Model size must be one of tiny224, small224, base224, base384.')

            self.original_num_patches = self.v.patch_embed.num_patches
            self.oringal_hw = int(self.original_num_patches ** 0.5)
            self.original_embedding_dim = self.v.pos_embed.shape[2]
            self.mlp_head = nn.Sequential(nn.LayerNorm(self.original_embedding_dim), nn.Linear(self.original_embedding_dim, label_dim))

            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches
            if verbose:
                print('frequncey stride={:d}, time stride={:d}'.format(fstride, tstride))
                print('number of patches={:d}'.format(num_patches))

            new_proj = torch.nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride))
            if imagenet_pretrain:
                new_proj.weight = torch.nn.Parameter(torch.sum(self.v.patch_embed.proj.weight, dim=1).unsqueeze(1))
                new_proj.bias = self.v.patch_embed.proj.bias
            self.v.patch_embed.proj = new_proj

            if imagenet_pretrain:
                new_pos_embed = self.v.pos_embed[:, 2:, :].detach().reshape(
                    1, self.original_num_patches, self.original_embedding_dim
                ).transpose(1, 2).reshape(
                    1, self.original_embedding_dim, self.oringal_hw, self.oringal_hw
                )
                if t_dim <= self.oringal_hw:
                    new_pos_embed = new_pos_embed[:, :, :, int(self.oringal_hw / 2) - int(t_dim / 2): int(self.oringal_hw / 2) - int(t_dim / 2) + t_dim]
                else:
                    new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(self.oringal_hw, t_dim), mode='bilinear')
                if f_dim <= self.oringal_hw:
                    new_pos_embed = new_pos_embed[:, :, int(self.oringal_hw / 2) - int(f_dim / 2): int(self.oringal_hw / 2) - int(f_dim / 2) + f_dim, :]
                else:
                    new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(f_dim, t_dim), mode='bilinear')
                new_pos_embed = new_pos_embed.reshape(1, self.original_embedding_dim, num_patches).transpose(1, 2)
                self.v.pos_embed = nn.Parameter(torch.cat([self.v.pos_embed[:, :2, :].detach(), new_pos_embed], dim=1))
            else:
                new_pos_embed = nn.Parameter(torch.zeros(1, self.v.patch_embed.num_patches + 2, self.original_embedding_dim))
                self.v.pos_embed = new_pos_embed
                trunc_normal_(self.v.pos_embed, std=.02)

        else:
            if audioset_pretrain and (imagenet_pretrain is False):
                raise ValueError('currently model pretrained on only audioset is not supported, please set imagenet_pretrain = True to use audioset pretrained model.')
            if model_size != 'base384':
                raise ValueError('currently only has base384 AudioSet pretrained model.')

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if os.path.exists('../../../pretrained_models/audioset_10_10_0.4593.pth') is False:
                audioset_mdl_url = 'https://www.dropbox.com/s/cv4knew8mvbrnvq/audioset_0.4593.pth?dl=1'
                wget.download(audioset_mdl_url, out='../../pretrained_models/audioset_10_10_0.4593.pth')

            sd = torch.load('../../../pretrained_models/audioset_10_10_0.4593.pth', map_location=device)
            audio_model = ASTModel(
                label_dim=527, fstride=10, tstride=10, input_fdim=16, input_tdim=16,
                imagenet_pretrain=False, audioset_pretrain=False, model_size='base384', verbose=False
            )
            audio_model = torch.nn.DataParallel(audio_model)
            audio_model.load_state_dict(sd, strict=False)
            self.v = audio_model.module.v
            self.original_embedding_dim = self.v.pos_embed.shape[2]
            self.mlp_head = nn.Sequential(nn.LayerNorm(self.original_embedding_dim), nn.Linear(self.original_embedding_dim, label_dim))

            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches
            if verbose:
                print('frequncey stride={:d}, time stride={:d}'.format(fstride, tstride))
                print('number of patches={:d}'.format(num_patches))

            new_pos_embed = self.v.pos_embed[:, 2:, :].detach().reshape(1, 1212, 768).transpose(1, 2).reshape(1, 768, 12, 101)
            if t_dim < 101:
                new_pos_embed = new_pos_embed[:, :, :, 50 - int(t_dim/2): 50 - int(t_dim/2) + t_dim]
            else:
                new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(12, t_dim), mode='bilinear')
            if f_dim < 12:
                new_pos_embed = new_pos_embed[:, :, 6 - int(f_dim/2): 6 - int(f_dim/2) + f_dim, :]
            elif f_dim > 12:
                new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(f_dim, t_dim), mode='bilinear')
            new_pos_embed = new_pos_embed.reshape(1, 768, num_patches).transpose(1, 2)
            self.v.pos_embed = nn.Parameter(torch.cat([self.v.pos_embed[:, :2, :].detach(), new_pos_embed], dim=1))

    def get_shape(self, fstride, tstride, input_fdim=128, input_tdim=1024):
        test_input = torch.randn(1, 1, input_fdim, input_tdim)
        test_proj = nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride))
        test_out = test_proj(test_input)
        f_dim = test_out.shape[2]
        t_dim = test_out.shape[3]
        return f_dim, t_dim

    @autocast()
    def forward(self, x):
        x = x.unsqueeze(1)
        x = x.transpose(2, 3)

        B = x.shape[0]
        x = self.v.patch_embed(x)
        cls_tokens = self.v.cls_token.expand(B, -1, -1)
        dist_token = self.v.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)
        x = x + self.v.pos_embed
        x = self.v.pos_drop(x)
        for blk in self.v.blocks:
            x = blk(x)
        x = self.v.norm(x)
        x = (x[:, 0] + x[:, 1]) / 2
        x = self.mlp_head(x)  # (B,365)
        return x


# ===========================
# Room Encoder (输出 365)
# ===========================
class embedding_module_log(nn.Module):
    def __init__(self, funcs=[torch.sin, torch.cos], num_freqs=20, max_freq=10, ch_dim=1, include_in=True):
        super().__init__()
        self.functions = funcs
        self.freqs = torch.nn.Parameter(
            2.0**torch.from_numpy(np.linspace(start=0.0, stop=max_freq, num=num_freqs).astype(np.single)),
            requires_grad=False
        )
        self.ch_dim = ch_dim
        self.include_in = include_in

    def forward(self, x_input):
        out_list = [x_input] if self.include_in else []
        for func in self.functions:
            for freq in self.freqs:
                out_list.append(func(x_input * freq))
        return torch.cat(out_list, dim=self.ch_dim)


# ---- 房间特征提取 ----
class RoomEncoder(nn.Module):
    def __init__(self, encoder,input_dim=6, output_dim=165,device=None):
        super().__init__()
        # 先进行正余弦编码
        self.embedding = embedding_module_log(num_freqs=10, max_freq=7, ch_dim=1)
        self.room_proj = nn.Sequential(
            nn.Linear(126, 126),
            nn.ReLU(),                  # 激活函数
            nn.Linear(126, 165)  # 最后输出365维的特征向量
        )
        self.encoder = encoder
        self.device = encoder.device
        self.reflection_vit = ReflectionViT(
            in_channels=3,
            embed_dim=128,
            patch_size=16,
            num_layers=4,
            num_heads=4,
            mlp_dim=256
        )

        self.reflection_encoder = ReflectionEncoder365(
            vit=self.reflection_vit,
            embed_dim=128,
            out_dim=100
        )

        self.reflection_vit.to(self.device)
        self.reflection_encoder.to(self.device)
        ###### 平均池化下采样（无参数，仅做平滑下采样，轻量） ########
        self.d_downsample = nn.AvgPool2d(
            kernel_size=14,  # 池化核大小
            stride=14,       # 步幅=4，分辨率降到56x56
            padding=0
        )

    def forward(self, room_xyz, x_img):
        # 先进行正余弦编码
        encoded_room = self.embedding(room_xyz)
        room_xyz = room_xyz.to(self.device)
        d = self.encoder.predict_depth(x_img)
        d = self.d_downsample(d)
        Is_rf, Ir_rf, I_coord = generate_reflection_maps_from_tensor(d, room_xyz)
        Is_rf = torch.nan_to_num(Is_rf, nan=0.0, posinf=1e4, neginf=-1e4)
        Ir_rf = torch.nan_to_num(Ir_rf, nan=0.0, posinf=1e4, neginf=-1e4)
        gs_rf = self.reflection_encoder(Is_rf)  # [B, 100]
        gr_rf = self.reflection_encoder(Ir_rf)  # [B, 100]

        # 将编码后的房间特征传入全连接层
        room_feat = self.room_proj(encoded_room)
        room_feat = torch.cat((room_feat, gs_rf, gr_rf), dim=1)
        return room_feat


# ===========================
# InfoNCE (365->365)
# ===========================
class ProjectionHead365(nn.Module):
    def __init__(self, dim=365, hidden_dim=365, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


def clip_style_infonce(a: torch.Tensor, b: torch.Tensor, logit_scale: torch.Tensor):
    """
    强制 fp32 以保证 AMP 下稳定 & 避免 Half/Float mismatch
    """
    a = a.float()
    b = b.float()
    logit_scale = logit_scale.float()

    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)

    logits = logit_scale.exp() * (a @ b.t())
    labels = torch.arange(a.size(0), device=a.device)
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_ab + loss_ba)


class MultiModalInfoNCE(nn.Module):
    def __init__(
        self,
        dim=365,
        learnable_temperature=True,
        init_temperature=0.07,
        use_projection_head=True,
        dropout=0.0,
        pairs=("img-speech", "img-reverb", "img-room"),
        lambda_room=1.0,
        lambda_pos=1.0,
        sigma_pos=1.0,
    ):
        super().__init__()
        self.dim = dim
        self.pairs = pairs
        self.lambda_room = float(lambda_room)
        self.lambda_pos = float(lambda_pos)
        self.sigma_pos = float(max(sigma_pos, 1e-6))

        init_logit_scale = torch.log(torch.tensor(1.0 / init_temperature))
        if learnable_temperature:
            self.logit_scale = nn.Parameter(init_logit_scale)
        else:
            self.register_buffer("logit_scale", init_logit_scale)

        if use_projection_head:
            self.proj_img = ProjectionHead365(dim=dim, hidden_dim=dim, dropout=dropout)
            self.proj_speech = ProjectionHead365(dim=dim, hidden_dim=dim, dropout=dropout)
            self.proj_reverb = ProjectionHead365(dim=dim, hidden_dim=dim, dropout=dropout)
            self.proj_room = ProjectionHead365(dim=dim, hidden_dim=dim, dropout=dropout)
        else:
            self.proj_img = nn.Identity()
            self.proj_speech = nn.Identity()
            self.proj_reverb = nn.Identity()
            self.proj_room = nn.Identity()

    def project(self, modality, x):
        if modality == "img":
            return self.proj_img(x).float()
        if modality == "speech":
            return self.proj_speech(x).float()
        if modality == "reverb":
            return self.proj_reverb(x).float()
        if modality == "room":
            return self.proj_room(x).float()
        raise ValueError(f"Unknown modality: {modality}")

    @staticmethod
    def _to_string_list(values):
        if values is None:
            return None
        if isinstance(values, str):
            return [values]
        if torch.is_tensor(values):
            values = values.detach().cpu().view(-1).tolist()
        else:
            values = list(values)
        return [str(value) for value in values]

    @staticmethod
    def _pairwise_string_match(values, device):
        values = MultiModalInfoNCE._to_string_list(values)
        if values is None:
            return None
        size = len(values)
        return torch.tensor(
            [[values[i] == values[j] for j in range(size)] for i in range(size)],
            device=device,
            dtype=torch.bool,
        )

    def weighted_pair_loss(self, anchor_z, other_z, room_groups=None, geometry=None, sample_ids=None, geometry_mask=None):
        anchor_z = F.normalize(anchor_z.float(), dim=-1)
        other_z = F.normalize(other_z.float(), dim=-1)

        if anchor_z.shape[0] < 2:
            return anchor_z.sum() * 0.0

        device = anchor_z.device
        logits = self.logit_scale.float().exp() * (anchor_z @ other_z.t())
        batch_size = logits.shape[0]

        neg_mask = ~torch.eye(batch_size, device=device, dtype=torch.bool)
        same_sample = self._pairwise_string_match(sample_ids, device)
        if same_sample is not None:
            neg_mask = neg_mask & (~same_sample)

        weights = torch.ones_like(logits, dtype=torch.float32)
        same_room = self._pairwise_string_match(room_groups, device)
        if same_room is not None:
            same_room_f = same_room.to(dtype=weights.dtype)
            weights = weights + (self.lambda_room * same_room_f)

            if geometry is not None and self.lambda_pos != 0.0:
                geometry = torch.as_tensor(geometry, device=device, dtype=torch.float32)
                geometry = torch.nan_to_num(geometry, nan=0.0, posinf=0.0, neginf=0.0)
                dist_sq = torch.cdist(geometry, geometry, p=2).pow(2)
                pos_term = torch.exp(-dist_sq / (self.sigma_pos ** 2))
                if geometry_mask is not None:
                    geometry_mask = torch.as_tensor(geometry_mask, device=device, dtype=torch.bool).view(-1)
                    valid_geometry = geometry_mask[:, None] & geometry_mask[None, :]
                else:
                    valid_geometry = torch.ones_like(same_room, dtype=torch.bool)
                weights = weights + (
                    self.lambda_pos
                    * (same_room & valid_geometry).to(dtype=weights.dtype)
                    * pos_term
                )

        weighted_neg_logits = logits + weights.clamp_min(1e-12).log()
        weighted_neg_logits = weighted_neg_logits.masked_fill(~neg_mask, float("-inf"))

        pos_logits = torch.diagonal(logits)
        denom_terms = torch.cat((pos_logits.unsqueeze(1), weighted_neg_logits), dim=1)
        return -(pos_logits - torch.logsumexp(denom_terms, dim=1)).mean()

    def forward(
        self,
        img_vec,
        speech_vec,
        reverb_vec,
        room_vec,
        room_groups=None,
        geometry=None,
        sample_ids=None,
        geometry_mask=None,
    ):
        img_z = self.project("img", img_vec)
        speech_z = self.project("speech", speech_vec)
        reverb_z = self.project("reverb", reverb_vec)
        room_z = self.project("room", room_vec)

        loss_dict = {}
        total = img_z.sum() * 0.0
        cnt = 0

        def add_loss(name, a, b):
            nonlocal total, cnt
            l = self.weighted_pair_loss(
                a,
                b,
                room_groups=room_groups,
                geometry=geometry,
                sample_ids=sample_ids,
                geometry_mask=geometry_mask,
            )
            loss_dict[f"nce_{name}"] = l
            total = total + l
            cnt += 1

        for p in self.pairs:
            if p == "img-speech":
                add_loss("img_speech", img_z, speech_z)
            elif p == "img-reverb":
                add_loss("img_reverb", img_z, reverb_z)
            elif p == "img-room":
                add_loss("img_room", img_z, room_z)
            elif p == "speech-reverb":
                add_loss("speech_reverb", speech_z, reverb_z)
            elif p == "speech-room":
                add_loss("speech_room", speech_z, room_z)
            elif p == "reverb-room":
                add_loss("reverb_room", reverb_z, room_z)

        loss_dict["nce_total"] = total / max(cnt, 1)
        return loss_dict


# ===========================
# Image2Reverb (完整)
# ===========================
class Image2Reverb(pl.LightningModule):
    def __init__(
        self,
        encoder_path,
        depthmodel_path,
        latent_dimension=512,
        spec="stft",
        d_threshold=0.2,
        t60p=True,
        constant_depth=None,
        test_callback=None,
        depth_backend="auto",
        depth_anything_encoder="auto",
        depth_anything_input_size=518,
        depth_anything_max_depth=20.0,
    ):
        super().__init__()
        self._latent_dimension = latent_dimension
        self._d_threshold = d_threshold
        self.constant_depth = constant_depth
        self.t60p = t60p
        self.confidence = {}
        self.tau = 50
        self.test_callback = test_callback

        self._opt = (d_threshold is not None) and (d_threshold > 0) and (d_threshold < 1)

        self.enc = Encoder(
            encoder_path,
            depthmodel_path,
            constant_depth=self.constant_depth,
            device=self.device,
            depth_backend=depth_backend,
            depth_anything_encoder=depth_anything_encoder,
            depth_anything_input_size=depth_anything_input_size,
            depth_anything_max_depth=depth_anything_max_depth,
        )
        self.speech_enc = SpeechEncoder()
        self.speech_ast_enc = ASTModel(label_dim=365, verbose=False)
        self.fusion_model = MultimodalFusionMLP()
        self.g = Generator(latent_dimension, spec == "mel")
        self.d = Discriminator(365, spec == "mel")
        self.validation_inputs = []
        self.stft_type = spec

        self.room_encoder = RoomEncoder(encoder=self.enc,input_dim=126, output_dim=365,device=self.device)

        self.nce = MultiModalInfoNCE(
            dim=365,
            learnable_temperature=True,
            init_temperature=0.07,
            use_projection_head=True,
            dropout=0.0,
            pairs=("img-speech", "img-reverb", "img-room")
        )
        self.lambda_nce = 10  # 可调 0.1

    @property
    def automatic_optimization(self) -> bool:
        return not self._opt

    @staticmethod
    def _to_vec365(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return x
        if x.dim() == 4:
            return x.mean(dim=(2, 3))
        if x.dim() == 3:
            return x.mean(dim=2)
        raise ValueError(f"Unexpected tensor shape for vec365: {x.shape}")

    def forward(self, x):
        f = self.enc.forward(x)[0]
        noise_c = (self._latent_dimension - f.shape[1]) if f.shape[1] < self._latent_dimension else f.shape[1]
        noise = torch.randn((f.shape[0], noise_c, f.shape[2], f.shape[3]), device=self.device, dtype=f.dtype)
        z = torch.cat((f, noise), 1)
        return self.g(z)

    def _cast_batch_dtype(self, rever, speech, spec, label, room_xyz):
        """
        统一 dtype：解决 RuntimeError: expected scalar type Half but found Float
        """
        model_dtype = next(self.parameters()).dtype
        rever = rever.to(dtype=model_dtype)
        speech = speech.to(dtype=model_dtype)
        spec = spec.to(dtype=model_dtype)
        label = label.to(dtype=model_dtype)
        room_xyz = room_xyz.to(dtype=model_dtype)
        return rever, speech, spec, label, room_xyz, model_dtype

    def training_step(self, batch, batch_idx, optimizer_idx):
        opts = None
        if self._opt:
            opts = self.optimizers()

        rever, speech, spec, label, room_xyz, p = batch
        rever, speech, spec, label, room_xyz, model_dtype = self._cast_batch_dtype(rever, speech, spec, label, room_xyz)
        # ---------- room ----------
        room = room_xyz  # 不要 room_xyz.float()
        room_feat = self.room_encoder(room, label)
        room_feat = room_feat.unsqueeze(2).unsqueeze(3)
        room_feat_normalized = F.normalize(room_feat, p=2, dim=1)

        # ---------- reverb ----------
        rever = rever.unsqueeze(1)
        rever = self.speech_enc.forward(rever)
        rever_normalized = F.normalize(rever, p=2, dim=1)

        # ---------- speech ----------
        spec.requires_grad = True
        speech = speech.squeeze(1)
        speech = speech.permute(0, 2, 1)
        sp_vec = self.speech_ast_enc(speech)         # (B,365)
        sp = sp_vec.unsqueeze(2).unsqueeze(3)        # (B,365,1,1)
        sp_normalized = F.normalize(sp, p=2, dim=1)

        # ---------- image ----------
        f = self.enc.forward(label)[0]
        f_normalized = F.normalize(f, p=2, dim=1)

        # clamp logit_scale（可选）
        if isinstance(self.nce.logit_scale, torch.nn.Parameter):
            self.nce.logit_scale.data.clamp_(0, 4.6052)

        # ==========================================================
        # InfoNCE：禁用 autocast + fp32
        with torch.cuda.amp.autocast(enabled=False):
            img_vec = self._to_vec365(f_normalized).float()
            speech_vec = self._to_vec365(sp_normalized).float()
            reverb_vec = self._to_vec365(rever_normalized).float()
            room_vec = self._to_vec365(room_feat_normalized).float()

            nce_losses = self.nce(img_vec, speech_vec, reverb_vec, room_vec)
            nce_total = nce_losses["nce_total"]
        # ==========================================================

        # fusion (仍 365 通道)
        fused_f = self.fusion_model(f_normalized, sp_normalized, rever_normalized, room_feat_normalized)

        # noise 用 fused_f.dtype
        noise_c = (self._latent_dimension - fused_f.shape[1]) if fused_f.shape[1] < self._latent_dimension else fused_f.shape[1]
        noise = torch.randn(
            (fused_f.shape[0], noise_c, fused_f.shape[2], fused_f.shape[3]),
            device=self.device,
            dtype=fused_f.dtype
        )
        z = torch.cat((fused_f, noise), 1)
        fake_spec = self.g(z)

        d_fake = self.d(fake_spec.detach(), fused_f)
        d_real = self.d(spec, fused_f)

        # =======================
        # Train Generator/Encoder
        # =======================
        if optimizer_idx == 0 or optimizer_idx == 1:
            d_fake2 = self.d(fake_spec.detach(), fused_f)
            G_loss1 = F.mse_loss(d_fake2, torch.ones_like(d_fake2))
            G_loss2 = F.l1_loss(torch.exp(fake_spec), torch.exp(spec)) + F.l1_loss(fake_spec, spec)

            spec_perm = spec.permute(0, 2, 3, 1)
            fake_perm = fake_spec.permute(0, 2, 3, 1)
            ld_loss = compute_spect_energy_decay_losses(
                loss_type="l1_loss",
                loss_weight=1e-2,
                gts=spec_perm,
                preds=fake_perm,
                mask=None,
                slice_till_direct_signal=False,
                direct_signal_len_in_ms=50,
                dont_collapse_across_freq_dim=False,
                sr=22050,
                hop_length=85,
                win_length=340
            )

            G_loss = G_loss1 + (LAMBDA * (G_loss2 + ld_loss))

            if self.t60p:
                t60_err = torch.Tensor([
                    compare_t60(torch.exp(a).sum(-2).squeeze(), torch.exp(b).sum(-2).squeeze())
                    for a, b in zip(spec_perm, fake_perm)
                ]).to(self.device).mean()
                self.log("t60", t60_err, on_step=True, on_epoch=True, prog_bar=True)

            total_loss = G_loss
            if optimizer_idx == 0:
                total_loss = total_loss + self.lambda_nce * nce_total

            # logs
            self.log("G_loss1", G_loss1, on_step=True, on_epoch=True, prog_bar=True)
            self.log("LAMBDA*G_loss2", LAMBDA * G_loss2, on_step=True, on_epoch=True, prog_bar=True)
            self.log("ld_loss", ld_loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log("nce_total", nce_total, on_step=True, on_epoch=True, prog_bar=True)
            for k, v in nce_losses.items():
                if k != "nce_total":
                    self.log(k, v, on_step=True, on_epoch=True, prog_bar=False)

            if self._opt:
                self.manual_backward(total_loss, opts[optimizer_idx])

                opts[optimizer_idx].step()
                opts[optimizer_idx].zero_grad()

            self.log("G_total", total_loss, on_step=True, on_epoch=True, prog_bar=True)
            return total_loss

        # =======================
        # Train Discriminator
        # =======================
        else:
            l_fakeD = F.mse_loss(d_fake, torch.zeros_like(d_fake))
            l_realD = F.mse_loss(d_real, torch.ones_like(d_real))
            D_loss = (l_realD + l_fakeD)

            if self._opt and (D_loss > self._d_threshold):
                self.manual_backward(D_loss, opts[optimizer_idx])
                opts[optimizer_idx].step()
                opts[optimizer_idx].zero_grad()

            self.log("D", D_loss, on_step=True, on_epoch=True, prog_bar=True)
            return D_loss

    def configure_optimizers(self):
        generator_mlp_params = list(self.g.parameters()) + list(self.fusion_model.parameters())
        g_optim = torch.optim.Adam(generator_mlp_params, lr=G_LR, betas=ADAM_BETA, eps=ADAM_EPS)

        d_optim = torch.optim.Adam(self.d.parameters(), lr=D_LR, betas=ADAM_BETA, eps=ADAM_EPS)

        encoder_params = list(self.enc.parameters()) + \
                         list(self.speech_enc.parameters()) + \
                         list(self.speech_ast_enc.parameters()) + \
                         list(self.room_encoder.parameters()) + \
                         list(self.nce.parameters())

        enc_optim = torch.optim.Adam(
            encoder_params,
            lr=ENC_LR,
            betas=ADAM_BETA,
            eps=ADAM_EPS
        )

        # enc_optim = torch.optim.Adam(
        #     [
        #         {"params": self.enc.parameters(), "lr": ENC_LR},
        #         {"params": self.speech_enc.parameters(), "lr": ENC_LR},
        #         {"params": self.speech_ast_enc.parameters(), "lr": ENC_LR},
        #         {"params": self.room_encoder.parameters(), "lr": ENC_LR},
        #         {"params": self.nce.parameters(), "lr": ENC_LR},
        #     ],
        #     lr=ENC_LR,
        #     betas=ADAM_BETA,
        #     eps=ADAM_EPS
        # )
        # # RoomEncoder单独优化器
        # room_encoder_params = list(self.room_encoder.parameters())
        # room_encoder_optim = torch.optim.Adam(
        #     room_encoder_params,
        #     lr=ENC_LR,  # 为了统一管理，给 room_encoder 设置一个学习率
        #     betas=ADAM_BETA,
        #     eps=ADAM_EPS
        # )
        return [enc_optim, g_optim, d_optim], []

    def validation_step(self, batch, batch_idx):
        rever, speech, spec, label, room_xyz, paths = batch
        rever, speech, spec, label, room_xyz, model_dtype = self._cast_batch_dtype(rever, speech, spec, label, room_xyz)

        room = room_xyz
        room_feat = self.room_encoder(room, label)
        room_feat = room_feat.unsqueeze(2).unsqueeze(3)
        room_feat_normalized = F.normalize(room_feat, p=2, dim=1)

        rever = rever.unsqueeze(1)
        rever = self.speech_enc.forward(rever)
        rever_normalized = F.normalize(rever, p=2, dim=1)

        speech = speech.squeeze(1)
        examples = [os.path.basename(s[:s.rfind("_")]) for _, s, _ in zip(*paths)]
        speech = speech.permute(0, 2, 1)
        sp_vec = self.speech_ast_enc(speech)
        sp = sp_vec.unsqueeze(2).unsqueeze(3)
        sp_normalized = F.normalize(sp, p=2, dim=1)

        f = self.enc.forward(label)[0]
        f_normalized = F.normalize(f, p=2, dim=1)

        fused_f = self.fusion_model(f_normalized, sp_normalized, rever_normalized, room_feat_normalized)

        noise_c = (self._latent_dimension - fused_f.shape[1]) if fused_f.shape[1] < self._latent_dimension else fused_f.shape[1]
        noise = torch.randn((fused_f.shape[0], noise_c, fused_f.shape[2], fused_f.shape[3]),
                            device=self.device, dtype=fused_f.dtype)
        z = torch.cat((fused_f, noise), 1)
        fake_spec = self.g(z)

        stft = LogMel() if self.stft_type == "mel" else STFT()
        y_r = [stft.inverse(s.squeeze()) for s in spec]
        y_f = [stft.inverse(s.squeeze()) for s in fake_spec]

        val_pct = 1
        try:
            f_rt60 = lambda x: pyroomacoustics.experimental.rt60.measure_rt60(x, 22050)
            t60_r = [f_rt60(y) for y in y_r if len(y)]
            t60_f = [f_rt60(y) for y in y_f if len(y)]
            val_pct = numpy.mean([((t_b - t_a) / t_a) for t_a, t_b in zip(t60_r, t60_f)])
        except:
            pass

        return {"val_t60err": val_pct, "val_spec": fake_spec, "val_audio": torch.Tensor(y_f), "val_img": label, "val_examples": examples}

    def validation_epoch_end(self, outputs):
        if not len(outputs):
            return

        val_t60errmean = torch.Tensor([output["val_t60err"] for output in outputs]).mean()
        self.log("val_t60err", val_t60errmean, on_epoch=True, prog_bar=True)

        grid = torchvision.utils.make_grid([torch.flip(x, [0]) for y in [output["val_spec"] for output in outputs] for x in y])
        self.logger.experiment.add_image("generated_spectrograms", grid, self.current_epoch)

        grid = torchvision.utils.make_grid([x for y in [output["val_img"] for output in outputs] for x in y])
        self.logger.experiment.add_image("input_images_with_depthmaps", grid, self.current_epoch)

        for output in outputs:
            for example, audio in zip(output["val_examples"], output["val_audio"]):
                y = audio.unsqueeze(0)
                self.logger.experiment.add_audio("generated_audio_%s" % example, y, sample_rate=22050)

        print("Writing confidence.json.")
        with open("confidence.json", "w") as json_file:
            json.dump(self.confidence, json_file, indent=4)

    def test_step(self, batch, batch_idx):
        rever, speech, spec, label, room_xyz, paths = batch
        rever, speech, spec, label, room_xyz, model_dtype = self._cast_batch_dtype(rever, speech, spec, label, room_xyz)

        room = room_xyz
        room_feat = self.room_encoder(room, label)
        room_feat = room_feat.unsqueeze(2).unsqueeze(3)
        room_feat_normalized = F.normalize(room_feat, p=2, dim=1)

        rever = rever.unsqueeze(1)
        rever = self.speech_enc.forward(rever)
        rever_normalized = F.normalize(rever, p=2, dim=1)

        speech = speech.squeeze(1)
        examples = [os.path.basename(s[:s.rfind("_")]) for _, s, _ in zip(*paths)]
        speech = speech.permute(0, 2, 1)
        sp_vec = self.speech_ast_enc(speech)
        sp = sp_vec.unsqueeze(2).unsqueeze(3)
        sp_normalized = F.normalize(sp, p=2, dim=1)

        f, img = self.enc.forward(label)
        img = (img + 1) * 0.5
        f_normalized = F.normalize(f, p=2, dim=1)

        fused_f = self.fusion_model(f_normalized, sp_normalized, rever_normalized, room_feat_normalized)

        noise_c = (self._latent_dimension - fused_f.shape[1]) if fused_f.shape[1] < self._latent_dimension else fused_f.shape[1]
        noise = torch.randn((fused_f.shape[0], noise_c, fused_f.shape[2], fused_f.shape[3]),
                            device=self.device, dtype=fused_f.dtype)
        z = torch.cat((fused_f, noise), 1)
        fake_spec = self.g(z)

        stft = LogMel() if self.stft_type == "mel" else STFT()
        y_r = [stft.inverse(s.squeeze()) for s in spec]
        y_f = [stft.inverse(s.squeeze()) for s in fake_spec]

        f_rt60 = lambda x: pyroomacoustics.experimental.rt60.measure_rt60(x, 22050)
        val_pct = []
        for y_real, y_fake in zip(y_r, y_f):
            try:
                t_a = f_rt60(y_real)
                t_b = f_rt60(y_fake)
                val_pct.append((t_b - t_a) / t_a)
            except:
                val_pct.append(numpy.nan)

        return {"test_t60err": val_pct, "test_spec": fake_spec, "test_audio": y_f, "test_img": img, "test_examples": examples}

    def test_epoch_end(self, outputs):
        if not self.test_callback:
            return

        examples, t60, spec_images, audio, input_images, input_depthmaps = [], [], [], [], [], []
        for output in outputs:
            for i in range(len(output["test_examples"])):
                img = output["test_img"][i]
                if img.shape[0] == 3:
                    rgb = img
                    img = torch.cat((rgb, torch.zeros((1, rgb.shape[1], rgb.shape[2]), device=self.device)), 0)

                t60.append(output["test_t60err"][i])
                spec_images.append(output["test_spec"][i].cpu().squeeze().detach().numpy())
                audio.append(output["test_audio"][i])
                input_images.append(img.cpu().squeeze().permute(1, 2, 0)[:, :, :-1].detach().numpy())
                input_depthmaps.append(img.cpu().squeeze().permute(1, 2, 0)[:, :, -1].squeeze().detach().numpy())
                examples.append(output["test_examples"][i])

        self.test_callback(examples, t60, spec_images, audio, input_images, input_depthmaps)
