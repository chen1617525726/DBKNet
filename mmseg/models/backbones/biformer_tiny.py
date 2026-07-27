# Copyright (c) OpenMMLab. All rights reserved.
"""
BiFormerTiny Backbone for mmsegmentation.

Based on BiFormer implementation in mmseg.
"""
import math
from collections import OrderedDict
from functools import partial
from typing import Optional, Union

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from mmcv.runner import BaseModule
from mmcv.utils import get_logger
from mmseg.models.builder import BACKBONES
from mmseg.utils import get_root_logger


# Import BiLevelRoutingAttention from mmseg biformer_models
try:
    from mmseg.models.decode_heads.biformer_models.ops.bra_legacy import BiLevelRoutingAttention
except ImportError as e:
    # Fallback: define a minimal version if import fails
    import warnings
    warnings.warn(f"Could not import BiLevelRoutingAttention from mmseg.models.decode_heads.biformer_models.ops.bra_legacy: {e}")
    warnings.warn("Please ensure biformer_models/ops/bra_legacy.py exists in mmseg/models/decode_heads/")
    BiLevelRoutingAttention = None


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        """
        x: NHWC tensor
        """
        x = x.permute(0, 3, 1, 2)  # NCHW
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NHWC
        return x


class Attention(nn.Module):
    """Vanilla attention"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        """
        args:
            x: NHWC tensor
        return:
            NHWC tensor
        """
        _, H, W, _ = x.size()
        x = rearrange(x, 'n h w c -> n (h w) c')
        
        B, N, C = x.shape        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        x = rearrange(x, 'n (h w) c -> n h w c', h=H, w=W)
        return x


class AttentionLePE(nn.Module):
    """Attention with LePE"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., side_dwconv=5):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, stride=1, padding=side_dwconv//2, groups=dim) if side_dwconv > 0 else \
                    lambda x: torch.zeros_like(x)

    def forward(self, x):
        """
        args:
            x: NHWC tensor
        return:
            NHWC tensor
        """
        _, H, W, _ = x.size()
        x = rearrange(x, 'n h w c -> n (h w) c')
        
        B, N, C = x.shape        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        lepe = self.lepe(rearrange(x, 'n (h w) c -> n c h w', h=H, w=W))
        lepe = rearrange(lepe, 'n c h w -> n (h w) c')

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + lepe

        x = self.proj(x)
        x = self.proj_drop(x)

        x = rearrange(x, 'n (h w) c -> n h w c', h=H, w=W)
        return x


class Block(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=-1,
                 num_heads=8, n_win=7, qk_dim=None, qk_scale=None,
                 kv_per_win=4, kv_downsample_ratio=4, kv_downsample_kernel=None, kv_downsample_mode='ada_avgpool',
                 topk=4, param_attention="qkvo", param_routing=False, diff_routing=False, soft_routing=False, 
                 mlp_ratio=4, mlp_dwconv=False,
                 side_dwconv=5, before_attn_dwconv=3, pre_norm=True, auto_pad=False):
        super().__init__()
        qk_dim = qk_dim or dim

        # modules
        if before_attn_dwconv > 0:
            self.pos_embed = nn.Conv2d(dim, dim, kernel_size=before_attn_dwconv, padding=1, groups=dim)
        else:
            self.pos_embed = lambda x: 0
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        
        if topk > 0:
            if BiLevelRoutingAttention is not None:
                self.attn = BiLevelRoutingAttention(dim=dim, num_heads=num_heads, n_win=n_win, qk_dim=qk_dim,
                                                    qk_scale=qk_scale, kv_per_win=kv_per_win, 
                                                    kv_downsample_ratio=kv_downsample_ratio,
                                                    kv_downsample_kernel=kv_downsample_kernel, 
                                                    kv_downsample_mode=kv_downsample_mode,
                                                    topk=topk, param_attention=param_attention, 
                                                    param_routing=param_routing,
                                                    diff_routing=diff_routing, soft_routing=soft_routing, 
                                                    side_dwconv=side_dwconv,
                                                    auto_pad=auto_pad)
            else:
                # Fallback to AttentionLePE if BiLevelRoutingAttention is not available
                import warnings
                warnings.warn(f"BiLevelRoutingAttention is not available, using AttentionLePE as fallback for topk={topk}")
                self.attn = AttentionLePE(dim=dim, side_dwconv=side_dwconv)
        elif topk == -1:
            self.attn = Attention(dim=dim)
        elif topk == -2:
            self.attn = AttentionLePE(dim=dim, side_dwconv=side_dwconv)
        elif topk == 0:
            self.attn = nn.Sequential(Rearrange('n h w c -> n c h w'),
                                      nn.Conv2d(dim, dim, 1),
                                      nn.Conv2d(dim, dim, 5, padding=2, groups=dim),
                                      nn.Conv2d(dim, dim, 1),
                                      Rearrange('n c h w -> n h w c')
                                     )
        else:
            raise ValueError(f"Invalid topk value: {topk}")
            
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(mlp_ratio*dim)),
                                 DWConv(int(mlp_ratio*dim)) if mlp_dwconv else nn.Identity(),
                                 nn.GELU(),
                                 nn.Linear(int(mlp_ratio*dim), dim)
                                )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # tricks: layer scale & pre_norm/post_norm
        if layer_scale_init_value > 0:
            self.use_layer_scale = True
            self.gamma1 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            self.gamma2 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        else:
            self.use_layer_scale = False
        self.pre_norm = pre_norm

    def forward(self, x):
        """
        x: NCHW tensor
        """
        # conv pos embedding
        x = x + self.pos_embed(x)
        # permute to NHWC tensor for attention & mlp
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)

        # attention & mlp
        if self.pre_norm:
            if self.use_layer_scale:
                x = x + self.drop_path(self.gamma1 * self.attn(self.norm1(x)))
                x = x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))
            else:
                x = x + self.drop_path(self.attn(self.norm1(x)))
                x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            if self.use_layer_scale:
                x = self.norm1(x + self.drop_path(self.gamma1 * self.attn(x)))
                x = self.norm2(x + self.drop_path(self.gamma2 * self.mlp(x)))
            else:
                x = self.norm1(x + self.drop_path(self.attn(x)))
                x = self.norm2(x + self.drop_path(self.mlp(x)))

        # permute back
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        return x


@BACKBONES.register_module()
class BiFormerTiny(BaseModule):
    """BiFormerTiny backbone for semantic segmentation.
    
    Args:
        in_channels (int): Number of input channels. Default: 6.
        depth (list): Depth of each stage. Default: [2, 2, 8, 2].
        embed_dim (list): Embedding dimension of each stage. Default: [64, 128, 256, 512].
        out_indices (tuple): Output indices. Default: (0, 1, 2, 3).
        drop_path_rate (float): Stochastic depth rate. Default: 0.0.
        drop_rate (float): Dropout rate. Default: 0.0.
        pretrained (str, optional): Path to pretrained weights. Default: None.
        init_cfg (dict, optional): Initialization config. Default: None.
    """
    
    def __init__(self,
                 in_channels=6,
                 depth=[2, 2, 8, 2],
                 embed_dim=[64, 128, 256, 512],
                 out_indices=(0, 1, 2, 3),
                 drop_path_rate=0.0,
                 drop_rate=0.0,
                 pretrained=None,
                 init_cfg=None,
                 **kwargs):
        super(BiFormerTiny, self).__init__(init_cfg)
        
        self.num_features = self.embed_dim = embed_dim
        self.out_indices = out_indices

        # BiFormerTiny specific parameters
        head_dim = 32
        n_win = 7
        kv_downsample_mode = 'identity'
        kv_per_wins = [-1, -1, -1, -1]
        topks = [1, 4, 16, -2]
        side_dwconv = 5
        before_attn_dwconv = 3
        layer_scale_init_value = -1
        qk_dims = [64, 128, 256, 512]
        mlp_ratios = [3, 3, 3, 3]
        param_routing = False
        diff_routing = False
        soft_routing = False
        pre_norm = True
        kv_downsample_kernels = [4, 2, 1, 1]
        kv_downsample_ratios = [4, 2, 1, 1]
        param_attention = 'qkvo'
        mlp_dwconv = False
        
        ############ downsample layers (patch embeddings) ######################
        self.downsample_layers = nn.ModuleList()
        # First stem: 6 channels -> embed_dim[0]
        stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim[0] // 2, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.BatchNorm2d(embed_dim[0] // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim[0] // 2, embed_dim[0], kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.BatchNorm2d(embed_dim[0]),
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.Conv2d(embed_dim[i], embed_dim[i+1], kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
                nn.BatchNorm2d(embed_dim[i+1])
            )
            self.downsample_layers.append(downsample_layer)
        ##########################################################################

        self.stages = nn.ModuleList()
        nheads = [dim // head_dim for dim in qk_dims]
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))] 
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=embed_dim[i], drop_path=dp_rates[cur + j], 
                        layer_scale_init_value=layer_scale_init_value,
                        topk=topks[i],
                        num_heads=nheads[i],
                        n_win=n_win,
                        qk_dim=qk_dims[i],
                        qk_scale=None,
                        kv_per_win=kv_per_wins[i],
                        kv_downsample_ratio=kv_downsample_ratios[i],
                        kv_downsample_kernel=kv_downsample_kernels[i],
                        kv_downsample_mode=kv_downsample_mode,
                        param_attention=param_attention,
                        param_routing=param_routing,
                        diff_routing=diff_routing,
                        soft_routing=soft_routing,
                        mlp_ratio=mlp_ratios[i],
                        mlp_dwconv=mlp_dwconv,
                        side_dwconv=side_dwconv,
                        before_attn_dwconv=before_attn_dwconv,
                        pre_norm=pre_norm,
                        auto_pad=True) for j in range(depth[i])],  # Enable auto_pad to handle non-divisible input sizes
            )
            self.stages.append(stage)
            cur += depth[i]

        ##########################################################################
        self.norm = nn.BatchNorm2d(embed_dim[-1])
        
        # Extra norms for dense tasks (like segmentation)
        self.extra_norms = nn.ModuleList()
        for i in range(4):
            self.extra_norms.append(nn.BatchNorm2d(embed_dim[i]))
        
        self.apply(self._init_weights)
        
        # Load pretrained weights from BiFormer checkpoint
        # Default path: ./checkpoints/biformer_tiny_best.pth
        default_pretrained_path = './checkpoints/biformer_tiny_best.pth'
        if pretrained is None and os.path.exists(default_pretrained_path):
            pretrained = default_pretrained_path
        
        if pretrained and os.path.exists(pretrained):
            self._load_biformer_pretrained(pretrained)
        elif pretrained:
            logger = get_root_logger()
            logger.warning(f'Pretrained weights not found at {pretrained}, skipping loading.')

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def _load_biformer_pretrained(self, pretrained_path):
        """Load pretrained weights from BiFormer checkpoint.
        
        Args:
            pretrained_path (str): Path to BiFormer pretrained checkpoint.
        """
        logger = get_root_logger()
        try:
            logger.info(f'Loading BiFormer pretrained weights from {pretrained_path}')
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            # Extract state_dict from checkpoint
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Remove head and final norm if present (BiFormer classification head)
            state_dict = {k: v for k, v in state_dict.items() 
                         if not k.startswith('head') and not (k == 'norm' and 'extra_norms' not in k)}
            
            # Handle channel mismatch for first layer (3 channels -> 6 channels)
            if 'downsample_layers.0.0.weight' in state_dict:
                old_weight = state_dict['downsample_layers.0.0.weight']
                if old_weight.shape[1] == 3:  # Original 3-channel input
                    # Initialize new conv for 6 channels
                    new_weight = self.downsample_layers[0][0].weight.data.clone()
                    # Copy first 3 channels
                    new_weight[:, :3] = old_weight
                    # Duplicate for channels 3-5
                    new_weight[:, 3:] = old_weight
                    state_dict['downsample_layers.0.0.weight'] = new_weight
                    logger.info('Adapted pretrained weights from 3 to 6 channels')
            
            # Load state dict
            msg = self.load_state_dict(state_dict, strict=False)
            logger.info(f'Successfully loaded BiFormer pretrained weights from {pretrained_path}')
            
            if hasattr(msg, 'missing_keys') and msg.missing_keys:
                logger.debug(f'Missing keys: {len(msg.missing_keys)} keys')
            if hasattr(msg, 'unexpected_keys') and msg.unexpected_keys:
                logger.debug(f'Unexpected keys: {len(msg.unexpected_keys)} keys')
                
        except Exception as e:
            logger.error(f'Failed to load BiFormer pretrained weights from {pretrained_path}: {e}')
            raise

    def forward(self, x):
        """Forward function.
        
        Args:
            x (Tensor): Input tensor of shape (N, C, H, W).
            
        Returns:
            tuple[Tensor]: Multi-level features.
        """
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in self.out_indices:
                outs.append(self.extra_norms[i](x))
        
        return tuple(outs)
