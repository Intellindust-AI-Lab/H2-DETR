"""
H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection
Copyright (c) 2026 The H2-DETR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from Edgecrafter (https://github.com/Intellindust-AI-Lab/EdgeCrafter)
"""
import math
from functools import partial
from pathlib import Path
from typing import Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from ..misc import dist_utils
from .utils import get_activation

__all__ = ["HierarchicalHybridViTAdapter"]


class ConvNormLayer_fuse(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size-1)//2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=g,
            padding=padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.ch_in, self.ch_out, self.kernel_size, self.stride, self.g, self.padding, self.bias = \
            ch_in, ch_out, kernel_size, stride, g, padding, bias

    def forward(self, x):
        if hasattr(self, 'conv_bn_fused'):
            y = self.conv_bn_fused(x)
        else:
            y = self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        if hasattr(self, 'conv_bn_fused'):
            return
        
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_bn_fused = nn.Conv2d(
            self.ch_in,
            self.ch_out,
            self.kernel_size,
            self.stride,
            groups=self.g,
            padding=self.padding,
            bias=True,
            device=kernel.device,
            dtype=kernel.dtype,)

        with torch.no_grad():
            self.conv_bn_fused.weight.copy_(kernel)
            self.conv_bn_fused.bias.copy_(bias)
        del self.conv
        del self.norm

    def get_equivalent_kernel_bias(self):
        return self._fuse_bn_tensor()

    def _fuse_bn_tensor(self):
        kernel = self.conv.weight
        running_mean = self.norm.running_mean
        running_var = self.norm.running_var
        gamma = self.norm.weight
        beta = self.norm.bias
        eps = self.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


# https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py
class C2f(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=3, expansion=0.5, bias=False, act='relu'):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvNormLayer_fuse(in_channels, hidden_channels * 2, 1, 1, bias=bias, act=act)
        self.m = nn.ModuleList(
            VGGBlock(hidden_channels, hidden_channels, act=act, use_identity_branch=True) 
            for _ in range(num_blocks)
        )
        self.cv2 = ConvNormLayer_fuse((2 + num_blocks) * hidden_channels, out_channels, 1, 1, bias=bias, act=act)


    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
    
class VGGBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu', use_identity_branch=False):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer_fuse(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer_fuse(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.rbr_identity = (nn.BatchNorm2d(ch_in)
                             if use_identity_branch and ch_in == ch_out else None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        if hasattr(self, 'rbr_reparam'):
            return self.act(self.rbr_reparam(x))
        
        out = self.conv1(x) + self.conv2(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.act(out)

    def get_equivalent_kernel_bias(self):
        k3, b3 = self.conv1.get_equivalent_kernel_bias()
        k1, b1 = self.conv2.get_equivalent_kernel_bias()
        kid, bid = self._fuse_bn_tensor(self.rbr_identity)
        return k3 + self._pad_1x1_to_3x3_tensor(k1) + kid, b3 + b1 + bid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel):
        if kernel is None:
            return 0
        return F.pad(kernel, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if not isinstance(branch, nn.BatchNorm2d):
            return 0, 0

        kernel_value = torch.zeros(
            (self.ch_out, self.ch_in, 3, 3),
            dtype=branch.weight.dtype,
            device=branch.weight.device,
        )
        idx = torch.arange(self.ch_out, device=branch.weight.device)
        kernel_value[idx, idx, 1, 1] = 1

        running_mean = branch.running_mean
        running_var = branch.running_var
        gamma = branch.weight
        beta = branch.bias
        eps = branch.eps
        std = (running_var + eps).sqrt()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel_value * scale, beta - running_mean * gamma / std

    def convert_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, 
                                     padding=1, 
                                     bias=True, 
                                     device=kernel.device,
                                     dtype=kernel.dtype)
        with torch.no_grad():
            self.rbr_reparam.weight.copy_(kernel)
            self.rbr_reparam.bias.copy_(bias)
        del self.conv1
        del self.conv2
        if self.rbr_identity is not None:
            del self.rbr_identity




class HierarchicalStem(nn.Module):
    def __init__(self, in_chans, out_dim, act='relu'):
        super().__init__()
        
        ratios = [2 ** (i-1) for i in range(3, 0, -1)]
        channels = [out_dim // r for r in ratios]
        channels.insert(0, in_chans)

        self.convs = nn.Sequential(*[
            ConvNormLayer_fuse(in_ch, out_ch, 3, 2, act=act)
            for in_ch, out_ch in zip(channels[:-1], channels[1:])
        ])
        

    def forward(self, x):
        return self.convs(x)



class RopePositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        head_dim = embed_dim // num_heads
        assert head_dim % 4 == 0, "Head dimension must be divisible by 4 for 2D RoPE"
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")

        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = head_dim
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype
        self.register_buffer(
            "periods",
            torch.empty(head_dim // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_weights()

    def forward(self, *, H: int, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.periods.device
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        dd = {"device": device, "dtype": dtype}

        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW
            coords_w = torch.arange(0.5, W, **dd) / max_HW
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H
            coords_w = torch.arange(0.5, W, **dd) / W
        else: # min
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW
            coords_w = torch.arange(0.5, W, **dd) / min_HW

        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
        coords = coords.flatten(0, 1)
        coords = 2.0 * coords - 1.0

        if self.training and self.shift_coords is not None:
            coords += torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)[None, :]
        if self.training and self.jitter_coords is not None:
            jitter = (torch.empty(2, **dd).uniform_(-np.log(self.jitter_coords), np.log(self.jitter_coords))).exp()
            coords *= jitter[None, :]
        if self.training and self.rescale_coords is not None:
            rescale = (torch.empty(1, **dd).uniform_(-np.log(self.rescale_coords), np.log(self.rescale_coords))).exp()
            coords *= rescale

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).repeat(1, 2)

        sin = torch.sin(angles)
        cos = torch.cos(angles)
        return sin.unsqueeze(0).unsqueeze(0), cos.unsqueeze(0).unsqueeze(0)

    def _init_weights(self):
        device = self.periods.device
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        if self.base is not None:
            periods = self.base ** (2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2))
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)
            periods = self.max_period * (base ** (exponents - 1))
        self.periods.data.copy_(periods)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, sin, cos):
    """Applies RoPE to the input tensor."""
    return (x * cos) + (rotate_half(x) * sin)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        x = self.act(self.fc1(x)) 
        x = self.drop(x) 
        x = self.fc2(x) 
        x = self.drop(x)
        return x

def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    return x.div(keep_prob) * random_tensor.floor()


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)



class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope_sincos=None):
        B, N, C = x.shape
        # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # q, k, v = qkv.unbind(0)
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads) # .permute(2, 0, 3, 1, 4)
        # q, k, v = qkv.unbind(2)
        # q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))

        if rope_sincos is not None:
            sin, cos = rope_sincos
            q_cls, q_patch = q[:, :, :1, :], q[:, :, 1:, :]
            k_cls, k_patch = k[:, :, :1, :], k[:, :, 1:, :]

            q_patch = apply_rope(q_patch, sin, cos)
            k_patch = apply_rope(k_patch, sin, cos)

            q = torch.cat((q_cls, q_patch), dim=2)
            k = torch.cat((k_cls, k_patch), dim=2)

        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, 
                                                             dropout_p=self.attn_drop if self.training else 0.0,
                                                             )
        x = x.transpose(1, 2).reshape([B, N, C])
        x = self.proj(x)
        return self.proj_drop(x)

class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.SiLU,
        norm_layer=nn.LayerNorm,
        ffn_layer=Mlp,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = ffn_layer(in_features=dim, hidden_features=int(dim * ffn_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x, rope_sincos=None):
        attn_output = self.attn(self.norm1(x), rope_sincos=rope_sincos)
        x = x + self.drop_path(attn_output)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x



class HierarchicalHybridVisionTransformer(nn.Module):
    def __init__(
        self,
        embed_dims=(128, 192, 256),
        depths=(4, 6, 2),
        num_heads=(1, 6, 8),
        ffn_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=None,
        act_layer=None,
        ffn_layer=Mlp,
        conv_act="relu",
        expansion=0.5,
    ):
        super().__init__()
        if len(embed_dims) != 3 or len(depths) != 3 or len(num_heads) != 3:
            raise ValueError("embed_dims, depths and num_heads must all have length 3")

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.stem = HierarchicalStem(in_chans=3, out_dim=embed_dims[0], act=conv_act)
        
        self.conv_stage = C2f(in_channels=embed_dims[0], out_channels=embed_dims[0], 
                                num_blocks=depths[0], expansion=expansion, 
                                act=conv_act) if depths[0] > 0 else nn.Identity()

        self.downsamples = nn.ModuleList([ConvNormLayer_fuse(embed_dims[idx], embed_dims[idx+1], kernel_size=3, stride=2, act=conv_act) for idx in range(2)])

        self.stage_tokens = nn.ParameterList()
        self.rope_embeds = nn.ModuleList()
        self.stages = nn.ModuleList()
        
        for dim, depth, heads in zip(embed_dims[1:], depths[1:], num_heads[1:]):
            self.stage_tokens.append(nn.Parameter(torch.zeros(1, 1, dim)))
            self.rope_embeds.append(
                RopePositionEmbedding(
                    embed_dim=dim,
                    num_heads=heads,
                    base=100.0,
                    normalize_coords="separate",
                )
            )
            self.stages.append(
                nn.ModuleList(
                    [
                        Block(
                            dim=dim,
                            num_heads=heads,
                            ffn_ratio=ffn_ratio,
                            qkv_bias=qkv_bias,
                            drop=drop_rate,
                            attn_drop=attn_drop_rate,
                            drop_path=drop_path_rate,
                            norm_layer=norm_layer,
                            act_layer=act_layer,
                            ffn_layer=ffn_layer,
                        )
                        for _ in range(depth)
                    ]
                )
            )

        self.init_weights()

    def init_weights(self):
        self.apply(self._init_vit_weights)
        for rope_embed in self.rope_embeds:
            rope_embed._init_weights()
        for stage_token in self.stage_tokens:
            nn.init.trunc_normal_(stage_token, std=0.02)

    @staticmethod
    def _init_vit_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def _forward_stage(
        self,
        x: torch.Tensor,
        blocks: nn.ModuleList,
        stage_token: nn.Parameter,
        rope_embed: RopePositionEmbedding,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        x_tokens = x.flatten(2).transpose(1, 2)
        register_token = stage_token.expand(b, -1, -1)
        x_tokens = torch.cat((register_token, x_tokens), dim=1)
        rope_sincos = rope_embed(H=h, W=w)

        for block in blocks:
            x_tokens = block(x_tokens, rope_sincos=rope_sincos)

        x_tokens = x_tokens[:, 1:]
        return x_tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs = []

        stem = self.stem(x)
        x = self.conv_stage(stem)
        outs.append(x)

        for downsample, stage, stage_token, rope_embed in zip(
            self.downsamples,
            self.stages,
            self.stage_tokens,
            self.rope_embeds,
        ):
            x = downsample(x)
            x = self._forward_stage(x, stage, stage_token, rope_embed)
            outs.append(x)
            
        return outs


@register()
class HierarchicalHybridViTAdapter(nn.Module):
    pretrained_urls = {
        # detection
        "h2vit_nano": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_nano.pth",
        "h2vit_tiny": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_tiny.pth",
        "h2vit_tinyplus": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_tinyplus.pth",
        "h2vit_small": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_small.pth",
        "h2vit_smallplus": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_smallplus.pth",
        
        # segmentation
        "h2vit_tiny_seg": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_tiny_seg.pth",
        "h2vit_tinyplus_seg": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_tinyplus_seg.pth",
        "h2vit_small_seg": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_small_seg.pth",
        "h2vit_smallplus_seg": "https://github.com/capsule2077/H2-DETR/releases/download/v1/h2vit_smallplus_seg.pth",
        
    }

    def __init__(
        self,
        name="h2vit_tiny",
        embed_dims=(128, 192, 192),
        depths=(4, 6, 1),
        num_heads=(2, 3, 4),
        proj_dim=256,
        ffn_ratio=4,
        drop_path_rate=0.0,
        qkv_bias=True,
        weights_path=None,
        skip_load_backbone=False,
        conv_act="relu",
        projector_act=None,
        **kwargs,
    ):
        super().__init__()
        if name not in self.pretrained_urls:
            raise ValueError(f"Unknown model name: {name}. Available: {list(self.pretrained_urls)}")
        self.name = name
        self.backbone = HierarchicalHybridVisionTransformer(
            embed_dims=embed_dims,
            depths=depths,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            drop_path_rate=drop_path_rate,
            qkv_bias=qkv_bias,
            conv_act=conv_act,
            **kwargs,
        )

        proj_dims = self._projector_dims(proj_dim, len(embed_dims))
        self.projector = nn.ModuleList(
            ConvNormLayer_fuse(in_dim, out_dim, kernel_size=1, stride=1, act=projector_act)
            if in_dim != out_dim
            else nn.Identity()
            for in_dim, out_dim in zip(embed_dims, proj_dims)
        )

        if not skip_load_backbone:
            self._load_weights(weights_path)

    @staticmethod
    def _projector_dims(proj_dim, num_levels: int) -> list[int]:
        if isinstance(proj_dim, int):
            return [proj_dim] * num_levels
        if not isinstance(proj_dim, Sequence):
            raise TypeError("proj_dim must be an int or a sequence")

        proj_dims = list(proj_dim)
        if len(proj_dims) != num_levels:
            raise ValueError("proj_dim must be an int or a sequence with the same length as embed_dims")
        return proj_dims

    def _load_weights(self, weights_path):
        url = self.pretrained_urls[self.name]

        if weights_path is None:
            print(
                "=" * 80 + "\n",
                "❌❌❌ WARNING: Pretrained ViT weights not loaded! ❌❌❌\n"
                "The model is running with randomly initialized parameters.\n"
                "This will severely degrade performance and convergence!\n"
                f"Please download the model manually from {url}.\n"
                "If you want to train from scratch, please set `skip_load_backbone=True` to skip this warning.\n",
                "=" * 80,
                sep="",
            )
            return

        path = Path(weights_path)
        if path.exists():
            state = torch.load(path, weights_only=True, map_location="cpu")
            self.backbone.load_state_dict(state, strict=True)
            print(
                "=" * 80 + "\n",
                "✅ Pretrained ViT weights loaded successfully!\n"
                f"📦 Weights file: {path}\n",
                "=" * 80,
                sep="",
            )
            return

        model_dir = Path(__file__).resolve().parents[2] / "h2vits"
        print(
            f"\nTrying to load pretrained ViT weights from {url}. "
            "If this fails, please download the model manually.\n"
            "If you have already downloaded the model, please check that `weights_path` is correct and the file exists."
        )

        if dist_utils.get_rank() == 0:
            torch.hub.load_state_dict_from_url(
                url,
                map_location="cpu",
                model_dir=model_dir,
                weights_only=True,
            )

        if dist_utils.is_dist_available_and_initialized():
            torch.distributed.barrier()

        model_path = model_dir / url.split("/")[-1]
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state, strict=True)
        print(
            "=" * 80 + "\n",
            "✅ Pretrained ViT weights loaded successfully!\n"
            f"📦 Weights downloaded to: {model_dir}\n",
            "=" * 80,
            sep="",
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.backbone(x)
        feats = [proj(feat) for proj, feat in zip(self.projector, feats)]
        
        return feats


if __name__ == "__main__":
    model = HierarchicalHybridVisionTransformer(
        embed_dims=(256, 256, 256),
        depths=(4, 6, 2),
        num_heads=(2, 4, 4),
        ffn_ratio=4,
        drop_path_rate=0.0,
        qkv_bias=True,
        expansion=1,
        conv_act="relu"
    )
    x = torch.randn(1, 3, 640, 640)
    feats = model(x)
    print("params num:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    for i, feat in enumerate(feats):
        print(f"Stage {i} feature shape: {feat.shape}")
