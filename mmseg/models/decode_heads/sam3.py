# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from typing import Optional, Tuple
from torch import Tensor

try:
    from einops import rearrange
    from einops.layers.torch import Rearrange
except ImportError:
    raise ImportError("einops is required. Install with: pip install einops")

try:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:
    # Fallback implementations
    def to_2tuple(x):
        return (x, x)


    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
        nn.init.normal_(tensor, mean=mean, std=std)


    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1 - self.drop_prob
            random_tensor = keep_prob + torch.rand(x.size(0), 1, 1, 1, device=x.device)
            random_tensor.floor_()
            output = x.div(keep_prob) * random_tensor
            return output

from ..builder import HEADS
from .decode_head import BaseDecodeHead


# ==================== 辅助函数和类 ====================

def gcd(a, b):
    """Calculate greatest common divisor."""
    while b:
        a, b = b, a % b
    return a


def _init_weights(module, name, scheme=''):
    """Initialize weights for a module."""
    if isinstance(module, nn.Conv2d):
        if scheme == 'normal':
            nn.init.normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        else:
            import math
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)


def act_layer(act, inplace=False, neg_slope=0.2, n_prelu=1):
    """Activation layer factory."""
    act = act.lower()
    if act == 'relu':
        layer = nn.ReLU(inplace)
    elif act == 'relu6':
        layer = nn.ReLU6(inplace)
    elif act == 'leakyrelu':
        layer = nn.LeakyReLU(neg_slope, inplace)
    elif act == 'gelu':
        layer = nn.GELU()
    elif act == 'hswish':
        layer = nn.Hardswish(inplace)
    else:
        layer = nn.ReLU(inplace)
    return layer


def channel_shuffle(x, groups):
    """Channel shuffle operation."""
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=2):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return a_w * a_h


class SaELayer(nn.Module):
    """Split and Enhance Layer with cardinality-based channel attention."""

    def __init__(self, in_channel, reduction=2):
        super(SaELayer, self).__init__()
        if in_channel < reduction or in_channel % reduction != 0:
            self.reduction = 1
            self.use_simple_attention = True
        else:
            self.reduction = reduction
            self.use_simple_attention = False

        self.cardinality = 4
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        if self.use_simple_attention:
            self.fc = nn.Sequential(
                nn.Linear(in_channel, in_channel, bias=False),
                nn.Sigmoid()
            )
        else:
            self.fc1 = nn.Sequential(
                nn.Linear(in_channel, in_channel // self.reduction, bias=False),
                nn.ReLU(inplace=True)
            )
            self.fc2 = nn.Sequential(
                nn.Linear(in_channel, in_channel // self.reduction, bias=False),
                nn.ReLU(inplace=True)
            )
            self.fc3 = nn.Sequential(
                nn.Linear(in_channel, in_channel // self.reduction, bias=False),
                nn.ReLU(inplace=True)
            )
            self.fc4 = nn.Sequential(
                nn.Linear(in_channel, in_channel // self.reduction, bias=False),
                nn.ReLU(inplace=True)
            )

            self.fc = nn.Sequential(
                nn.Linear(in_channel // self.reduction * self.cardinality, in_channel, bias=False),
                nn.Sigmoid()
            )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)

        if self.use_simple_attention:
            y_ex_dim = self.fc(y).view(b, c, 1, 1)
        else:
            y1 = self.fc1(y)
            y2 = self.fc2(y)
            y3 = self.fc3(y)
            y4 = self.fc4(y)
            y_concate = torch.cat([y1, y2, y3, y4], dim=1)
            y_ex_dim = self.fc(y_concate).view(b, c, 1, 1)

        return x * y_ex_dim.expand_as(x)


class ConvSwinMerge(nn.Module):
    """ConvSwinMerge module - lightweight alternative to D2T."""

    def __init__(self, inp, oup):
        super(ConvSwinMerge, self).__init__()
        self.coord_att = CoordAtt(inp, oup)
        self.conv = nn.Sequential(
            nn.Conv2d(inp, oup, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(oup),
            nn.ReLU(inplace=True),
            nn.Conv2d(oup, oup, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(oup),
            nn.ReLU(inplace=True)
        )
        self.sae = SaELayer(oup)

    def forward(self, x):
        out = self.coord_att(x) + x
        out = self.conv(out) + out
        out = self.sae(out)
        return out


class ChannelAdapter(nn.Module):
    """通道适配器：将单通道扩展到更大的通道数，以便BiformerBlock模块能有效工作"""

    def __init__(self, in_channels=1, out_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # 扩展层：1 -> out_channels
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # 压缩层：out_channels -> 1
        self.compress = nn.Sequential(
            nn.Conv2d(out_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x, reverse=False):
        """
        Args:
            x: Input tensor (B, C, H, W)
            reverse: If True, compress from out_channels to in_channels;
                     If False, expand from in_channels to out_channels
        """
        if reverse:
            return self.compress(x)
        else:
            return self.expand(x)


# ==================== BiformerBlock相关模块 ====================

class TopkRouting(nn.Module):
    """differentiable topk routing with scaling"""

    def __init__(self, qk_dim, topk=4, qk_scale=None, param_routing=False, diff_routing=False):
        super().__init__()
        self.topk = topk
        self.qk_dim = qk_dim
        self.scale = qk_scale or qk_dim ** -0.5
        self.diff_routing = diff_routing
        self.emb = nn.Linear(qk_dim, qk_dim) if param_routing else nn.Identity()
        self.routing_act = nn.Softmax(dim=-1)

    def forward(self, query: Tensor, key: Tensor) -> Tuple[Tensor]:
        if not self.diff_routing:
            query, key = query.detach(), key.detach()
        query_hat, key_hat = self.emb(query), self.emb(key)
        attn_logit = (query_hat * self.scale) @ key_hat.transpose(-2, -1)
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=-1)
        r_weight = self.routing_act(topk_attn_logit)
        return r_weight, topk_index


class KVGather(nn.Module):
    def __init__(self, mul_weight='none'):
        super().__init__()
        assert mul_weight in ['none', 'soft', 'hard']
        self.mul_weight = mul_weight

    def forward(self, r_idx: Tensor, r_weight: Tensor, kv: Tensor):
        n, p2, w2, c_kv = kv.size()
        topk = r_idx.size(-1)
        topk_kv = torch.gather(kv.view(n, 1, p2, w2, c_kv).expand(-1, p2, -1, -1, -1),
                               dim=2,
                               index=r_idx.view(n, p2, topk, 1, 1).expand(-1, -1, -1, w2, c_kv))
        if self.mul_weight == 'soft':
            topk_kv = r_weight.view(n, p2, topk, 1, 1) * topk_kv
        return topk_kv


class QKVLinear(nn.Module):
    def __init__(self, dim, qk_dim, bias=True):
        super().__init__()
        self.dim = dim
        self.qk_dim = qk_dim
        self.qkv = nn.Linear(dim, qk_dim + qk_dim + dim, bias=bias)

    def forward(self, x):
        q, kv = self.qkv(x).split([self.qk_dim, self.qk_dim + self.dim], dim=-1)
        return q, kv


class BiLevelRoutingAttention(nn.Module):
    def __init__(self, dim, num_heads=8, n_win=7, qk_dim=None, qk_scale=None,
                 kv_per_win=4, kv_downsample_ratio=4, kv_downsample_kernel=None, kv_downsample_mode='identity',
                 topk=4, param_attention="qkvo", param_routing=False, diff_routing=False, soft_routing=False,
                 side_dwconv=3, auto_pad=False):
        super().__init__()
        self.dim = dim
        self.n_win = n_win
        self.num_heads = num_heads
        self.qk_dim = qk_dim or dim
        assert self.qk_dim % num_heads == 0 and self.dim % num_heads == 0
        self.scale = qk_scale or self.qk_dim ** -0.5

        self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, stride=1, padding=side_dwconv // 2,
                              groups=dim) if side_dwconv > 0 else lambda x: torch.zeros_like(x)

        self.topk = topk
        self.param_routing = param_routing
        self.diff_routing = diff_routing
        self.soft_routing = soft_routing
        self.router = TopkRouting(qk_dim=self.qk_dim, qk_scale=self.scale, topk=self.topk,
                                  diff_routing=self.diff_routing, param_routing=self.param_routing)
        mul_weight = 'soft' if self.soft_routing else ('hard' if self.diff_routing else 'none')
        self.kv_gather = KVGather(mul_weight=mul_weight)

        self.param_attention = param_attention
        if self.param_attention == 'qkvo':
            self.qkv = QKVLinear(self.dim, self.qk_dim)
            self.wo = nn.Linear(dim, dim)
        elif self.param_attention == 'qkv':
            self.qkv = QKVLinear(self.dim, self.qk_dim)
            self.wo = nn.Identity()
        else:
            raise ValueError(f'param_attention mode {self.param_attention} is not surpported!')

        self.kv_downsample_mode = kv_downsample_mode
        self.kv_per_win = kv_per_win
        self.kv_downsample_ratio = kv_downsample_ratio
        self.kv_downsample_kenel = kv_downsample_kernel
        if self.kv_downsample_mode == 'ada_avgpool':
            assert self.kv_per_win is not None
            self.kv_down = nn.AdaptiveAvgPool2d(self.kv_per_win)
        elif self.kv_downsample_mode == 'ada_maxpool':
            assert self.kv_per_win is not None
            self.kv_down = nn.AdaptiveMaxPool2d(self.kv_per_win)
        elif self.kv_downsample_mode == 'maxpool':
            assert self.kv_downsample_ratio is not None
            self.kv_down = nn.MaxPool2d(self.kv_downsample_ratio) if self.kv_downsample_ratio > 1 else nn.Identity()
        elif self.kv_downsample_mode == 'avgpool':
            assert self.kv_downsample_ratio is not None
            self.kv_down = nn.AvgPool2d(self.kv_downsample_ratio) if self.kv_downsample_ratio > 1 else nn.Identity()
        elif self.kv_downsample_mode == 'identity':
            self.kv_down = nn.Identity()
        else:
            raise ValueError(f'kv_down_sample_mode {self.kv_downsample_mode} is not surpported!')

        self.attn_act = nn.Softmax(dim=-1)
        self.auto_pad = auto_pad

    def forward(self, x, ret_attn_mask=False):
        if self.auto_pad:
            N, H_in, W_in, C = x.size()
            pad_l = pad_t = 0
            pad_r = (self.n_win - W_in % self.n_win) % self.n_win
            pad_b = (self.n_win - H_in % self.n_win) % self.n_win
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
            _, H, W, _ = x.size()
        else:
            N, H, W, C = x.size()
            assert H % self.n_win == 0 and W % self.n_win == 0

        x = rearrange(x, "n (j h) (i w) c -> n (j i) h w c", j=self.n_win, i=self.n_win)
        q, kv = self.qkv(x)
        q_pix = rearrange(q, 'n p2 h w c -> n p2 (h w) c')
        kv_pix = self.kv_down(rearrange(kv, 'n p2 h w c -> (n p2) c h w'))
        kv_pix = rearrange(kv_pix, '(n j i) c h w -> n (j i) (h w) c', j=self.n_win, i=self.n_win)

        q_win, k_win = q.mean([2, 3]), kv[..., 0:self.qk_dim].mean([2, 3])
        lepe = self.lepe(rearrange(kv[..., self.qk_dim:], 'n (j i) h w c -> n c (j h) (i w)', j=self.n_win,
                                   i=self.n_win).contiguous())
        lepe = rearrange(lepe, 'n c (j h) (i w) -> n (j h) (i w) c', j=self.n_win, i=self.n_win)

        r_weight, r_idx = self.router(q_win, k_win)
        kv_pix_sel = self.kv_gather(r_idx=r_idx, r_weight=r_weight, kv=kv_pix)
        k_pix_sel, v_pix_sel = kv_pix_sel.split([self.qk_dim, self.dim], dim=-1)

        k_pix_sel = rearrange(k_pix_sel, 'n p2 k w2 (m c) -> (n p2) m c (k w2)', m=self.num_heads)
        v_pix_sel = rearrange(v_pix_sel, 'n p2 k w2 (m c) -> (n p2) m (k w2) c', m=self.num_heads)
        q_pix = rearrange(q_pix, 'n p2 w2 (m c) -> (n p2) m w2 c', m=self.num_heads)

        attn_weight = (q_pix * self.scale) @ k_pix_sel
        attn_weight = self.attn_act(attn_weight)
        out = attn_weight @ v_pix_sel
        out = rearrange(out, '(n j i) m (h w) c -> n (j h) (i w) (m c)', j=self.n_win, i=self.n_win,
                        h=H // self.n_win, w=W // self.n_win)

        out = out + lepe
        out = self.wo(out)

        if self.auto_pad and (pad_r > 0 or pad_b > 0):
            out = out[:, :H_in, :W_in, :].contiguous()

        if ret_attn_mask:
            return out, r_weight, r_idx, attn_weight
        else:
            return out


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        return x


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class FourierUnit(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, fu_kernel: int = 1,
                 padding_type: str = "reflect", fft_norm: str = "ortho",
                 use_only_freq: bool = True, norm_layer=nn.BatchNorm2d, bias: bool = True):
        super().__init__()
        self.fft_norm = fft_norm
        self.use_only_freq = use_only_freq
        self.inter_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=fu_kernel, stride=1,
                      padding=get_padding(fu_kernel), padding_mode=padding_type, bias=bias),
            norm_layer(out_channels * 2),
            nn.ReLU(True),
        )

    def forward(self, x):
        batch_size, ch, freq_dim, embed_dim = x.size()
        dims_to_fft = (-2,) if self.use_only_freq else (-2, -1)
        recover_length = (freq_dim,) if self.use_only_freq else (freq_dim, embed_dim)
        fft_representation = torch.fft.rfftn(x, dim=dims_to_fft, norm=self.fft_norm)
        fft_representation = torch.stack((fft_representation.real, fft_representation.imag), dim=2)
        ffted_dims = fft_representation.size()[-2:]
        fft_representation = fft_representation.view((batch_size, ch * 2,) + ffted_dims)
        fft_representation = (self.inter_conv(fft_representation).view(
            (batch_size, ch, 2,) + ffted_dims).permute(0, 1, 3, 4, 2))
        fft_representation = torch.complex(fft_representation[..., 0], fft_representation[..., 1])
        reconstructed_x = torch.fft.irfftn(fft_representation, dim=dims_to_fft, s=recover_length, norm=self.fft_norm)
        return reconstructed_x


class SpectralTransform(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, fu_kernel: int = 1,
                 padding_type: str = "reflect", fft_norm: str = "ortho",
                 use_only_freq: bool = True, norm_layer=nn.BatchNorm2d, bias: bool = False):
        super().__init__()
        halved_out_ch = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, halved_out_ch, kernel_size=1, stride=1, bias=bias),
            norm_layer(halved_out_ch),
            nn.ReLU(True),
        )
        self.fu = FourierUnit(halved_out_ch, halved_out_ch, fu_kernel=fu_kernel,
                              use_only_freq=use_only_freq, fft_norm=fft_norm,
                              padding_type=padding_type, norm_layer=norm_layer)
        self.conv2 = nn.Conv2d(halved_out_ch, out_channels, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        residual = self.conv1(x)
        x = self.fu(residual)
        x += residual
        x = self.conv2(x)
        return x


class FastFourierConvolution(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, alpha_in: float = 0.5,
                 alpha_out: float = 0.5, kernel_size: int = 3, padding_type: str = "reflect",
                 fu_kernel: int = 1, fft_norm: str = "ortho", bias: bool = True,
                 norm_layer=nn.BatchNorm2d, activation=nn.ReLU(True), use_only_freq: bool = True):
        super().__init__()
        self.global_in_channels = int(in_channels * alpha_in)
        self.local_in_channels = in_channels - self.global_in_channels
        self.global_out_channels = int(out_channels * alpha_out)
        self.local_out_channels = out_channels - self.global_out_channels

        padding = get_padding(kernel_size)
        self.l2l_layer = nn.Conv2d(self.local_in_channels, self.local_out_channels,
                                   kernel_size=kernel_size, stride=1, padding=padding,
                                   padding_mode=padding_type, bias=bias) if (
                    self.local_in_channels > 0 and self.local_out_channels > 0) else nn.Identity()
        self.l2g_layer = nn.Conv2d(self.local_in_channels, self.global_out_channels,
                                   kernel_size=kernel_size, stride=1, padding=padding,
                                   padding_mode=padding_type, bias=bias) if (
                    self.local_in_channels > 0 and self.global_out_channels > 0) else nn.Identity()
        self.g2l_layer = nn.Conv2d(self.global_in_channels, self.local_out_channels,
                                   kernel_size=kernel_size, stride=1, padding=padding,
                                   padding_mode=padding_type, bias=bias) if (
                    self.global_in_channels > 0 and self.local_out_channels > 0) else nn.Identity()
        self.g2g_layer = SpectralTransform(self.global_in_channels, self.global_out_channels,
                                           fu_kernel=fu_kernel, fft_norm=fft_norm,
                                           padding_type=padding_type, bias=bias,
                                           norm_layer=norm_layer, use_only_freq=use_only_freq) if (
                    self.global_in_channels > 0 and self.global_out_channels > 0) else nn.Identity()

        self.local_bn_relu = nn.Sequential(norm_layer(self.local_out_channels),
                                           activation) if self.local_out_channels != 0 else nn.Identity()
        self.global_bn_relu = nn.Sequential(norm_layer(self.global_out_channels),
                                            activation) if self.global_out_channels != 0 else nn.Identity()

    def forward(self, x):
        x_l, x_g = (x[:, : self.local_in_channels, ...],
                    x[:, self.local_in_channels:, ...])

        outputs = []
        if self.local_out_channels != 0:
            if x_l.size()[1] == 0:
                out_local = torch.zeros(x.size(0), self.local_out_channels, x.size(2), x.size(3), device=x.device,
                                        dtype=x.dtype)
            else:
                out_local = self.l2l_layer(x_l)
            if x_g.size()[1] != 0:
                out_local = out_local + self.g2l_layer(x_g)
            out_local = self.local_bn_relu(out_local)
            outputs.append(out_local)

        if self.global_out_channels != 0:
            if x_g.size()[1] == 0:
                out_global = torch.zeros(x.size(0), self.global_out_channels, x.size(2), x.size(3), device=x.device,
                                         dtype=x.dtype)
            else:
                out_global = self.g2g_layer(x_g)
            if x_l.size()[1] != 0:
                out_global = out_global + self.l2g_layer(x_l)
            out_global = self.global_bn_relu(out_global)
            outputs.append(out_global)

        if len(outputs) == 2:
            output = torch.cat(outputs, dim=1)
        elif len(outputs) == 1:
            output = outputs[0]
        else:
            output = torch.zeros(x.size(0), self.local_out_channels + self.global_out_channels, x.size(2), x.size(3),
                                 device=x.device, dtype=x.dtype)
        return output


class BiformerBlock(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=-1,
                 num_heads=4, n_win=8, qk_dim=None, qk_scale=None,
                 kv_per_win=8, kv_downsample_ratio=4, kv_downsample_kernel=None, kv_downsample_mode='ada_avgpool',
                 topk=4, param_attention="qkvo", param_routing=False, diff_routing=False, soft_routing=False,
                 mlp_ratio=4, mlp_dwconv=False,
                 side_dwconv=5, before_attn_dwconv=3, pre_norm=True, auto_pad=False):
        super().__init__()
        self.fast_conv = FastFourierConvolution(dim, dim)
        qk_dim = qk_dim or dim

        if before_attn_dwconv > 0:
            self.pos_embed = nn.Conv2d(dim, dim, kernel_size=before_attn_dwconv, padding=1, groups=dim)
        else:
            self.pos_embed = lambda x: 0
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = BiLevelRoutingAttention(dim=dim, num_heads=num_heads, n_win=n_win, qk_dim=qk_dim,
                                            qk_scale=qk_scale, kv_per_win=kv_per_win,
                                            kv_downsample_ratio=kv_downsample_ratio,
                                            kv_downsample_kernel=kv_downsample_kernel,
                                            kv_downsample_mode=kv_downsample_mode,
                                            topk=topk, param_attention=param_attention, param_routing=param_routing,
                                            diff_routing=diff_routing, soft_routing=soft_routing,
                                            side_dwconv=side_dwconv, auto_pad=auto_pad)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(mlp_ratio * dim)),
                                 DWConv(int(mlp_ratio * dim)) if mlp_dwconv else nn.Identity(),
                                 nn.GELU(),
                                 nn.Linear(int(mlp_ratio * dim), dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = self.fast_conv(x)
        x = x + self.pos_embed(x)
        x = x.permute(0, 2, 3, 1)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        x = x.permute(0, 3, 1, 2)
        return x


# ==================== SAM3 Decode Head ====================

@HEADS.register_module()
class SAM3(BaseDecodeHead):
    """SAM3 Decode Head with BiformerBlock and ConvSwinMerge enhancement.

    Args:
        in_channels (int): Input channels. Default: 3.
        enhance_channels (int): Enhanced channels for BiformerBlock. Default: 32.
        use_biformer (bool): Whether to use BiformerBlock enhancement. Default: False.
        use_conv_swin_merge (bool): Whether to use ConvSwinMerge enhancement. Default: False.
        use_channel_adapter (bool): Whether to use channel adapter (needed for BiformerBlock).
            Default: True if use_biformer is True, else False.
        input_transform (str): Input transform type. Default: None.
        sam_pretrained (str): Path to SAM pretrained weights. Default: None.
    """

    def __init__(self,
                 in_channels=3,
                 enhance_channels=32,
                 use_biformer=False,
                 use_conv_swin_merge=False,
                 use_channel_adapter=None,
                 input_transform=None,
                 sam_pretrained=None,
                 **kwargs):
        # Set input_transform to None for EncoderDecoderFull compatibility
        if input_transform is None:
            input_transform = None
        super(SAM3, self).__init__(in_channels=in_channels, input_transform=input_transform, **kwargs)

        self.enhance_channels = enhance_channels
        self.use_biformer = use_biformer
        self.use_conv_swin_merge = use_conv_swin_merge
        self.sam_pretrained = sam_pretrained

        # Determine if channel adapter is needed
        # Channel adapter is needed if BiformerBlock is used (BiformerBlock needs larger channels)
        if use_channel_adapter is None:
            use_channel_adapter = use_biformer

        self.use_channel_adapter = use_channel_adapter

        # Determine feature dimension
        # If BiformerBlock is used, we need to expand channels to enhance_channels
        # Otherwise, use in_channels directly
        if self.use_biformer:
            # BiformerBlock needs larger channels, so use channel adapter
            if self.use_channel_adapter:
                self.channel_adapter = ChannelAdapter(in_channels=in_channels, out_channels=enhance_channels)
                feature_dim = enhance_channels
            else:
                # Should not happen, but handle gracefully
                self.channel_adapter = None
                feature_dim = in_channels
        else:
            # No BiformerBlock, no need for channel expansion
            self.channel_adapter = None
            feature_dim = in_channels

        # BiformerBlock for feature enhancement (only if enabled)
        if self.use_biformer:
            self.biformer_block = BiformerBlock(
                dim=feature_dim,
                num_heads=2,  # Reduced from 4 to 2 for efficiency
                n_win=7,  # Changed from 8 to 7 for flexibility
                topk=2,  # Reduced from 4 to 2 for efficiency
                mlp_ratio=2,  # Reduced from 4 to 2 for efficiency
                side_dwconv=3,  # Reduced from 5 to 3
                before_attn_dwconv=3,
                auto_pad=True
            )
        else:
            self.biformer_block = None

        # ConvSwinMerge for feature fusion (only if enabled)
        if self.use_conv_swin_merge:
            # ConvSwinMerge works on the current feature dimension
            self.conv_swin_merge = ConvSwinMerge(inp=feature_dim, oup=feature_dim)
        else:
            self.conv_swin_merge = None

        # Final projection to channels
        self.proj = nn.Sequential(
            nn.Conv2d(feature_dim, self.channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True)
        )

    def init_weights(self):
        """Initialize weights.

        This method is called automatically by mmseg framework after model construction.
        If sam_pretrained is set, it will try to load compatible weights from SAM checkpoint.
        """
        if self.sam_pretrained is not None:
            self._load_sam_pretrained(self.sam_pretrained)
        else:
            # Default initialization
            self._default_init_weights()

    def _load_sam_pretrained(self, pretrained_path):
        """Load pretrained weights from SAM checkpoint.

        Note: SAM3 has a different architecture than SAM, so only compatible
        weights will be loaded. Most weights will use default initialization.
        """
        import os
        from mmcv.utils import get_logger

        logger = get_logger(__name__)

        if not os.path.exists(pretrained_path):
            logger.warning(f"SAM pretrained weights not found at {pretrained_path}, "
                           f"using default initialization")
            self._default_init_weights()
            return

        try:
            checkpoint = torch.load(pretrained_path, map_location='cpu')

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            # Try to load compatible weights (though SAM3 structure is different)
            # Most weights won't match, so we'll use default init for those
            model_dict = self.state_dict()
            pretrained_dict = {}

            # Try to match some common patterns (though unlikely to match)
            for k, v in state_dict.items():
                # Remove common prefixes
                k_clean = k.replace('module.', '').replace('image_encoder.', '').replace('mask_decoder.', '')

                # Try to find matching keys (very unlikely due to different architecture)
                if k_clean in model_dict:
                    if model_dict[k_clean].shape == v.shape:
                        pretrained_dict[k_clean] = v

            if len(pretrained_dict) > 0:
                model_dict.update(pretrained_dict)
                self.load_state_dict(model_dict, strict=False)
                logger.info(f"Loaded {len(pretrained_dict)} compatible weights from SAM checkpoint")
            else:
                logger.info("No compatible weights found in SAM checkpoint, using default initialization")

            # Always use default init for unmatched weights
            self._default_init_weights()

        except Exception as e:
            logger.warning(f"Failed to load SAM pretrained weights: {e}, using default initialization")
            self._default_init_weights()

    def _default_init_weights(self):
        """Default weight initialization."""
        # Initialize conv layers with kaiming normal
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # Initialize classification head with smaller std
        if hasattr(self, 'conv_seg'):
            nn.init.normal_(self.conv_seg.weight, std=0.01)
            if self.conv_seg.bias is not None:
                nn.init.constant_(self.conv_seg.bias, 0)

    def forward(self, inputs):
        """Forward function."""
        # For EncoderDecoderFull, inputs is the raw image tensor [B, C, H, W]
        # For EncoderDecoder, inputs is a list of feature maps
        if isinstance(inputs, (list, tuple)):
            # Handle list/tuple input (from EncoderDecoder)
            x = self._transform_inputs(inputs)
        elif isinstance(inputs, torch.Tensor):
            # Direct tensor input from EncoderDecoderFull
            x = inputs
        else:
            raise TypeError(f"Expected inputs to be Tensor or list/tuple, got {type(inputs)}")

        # Ensure x is 4D [B, C, H, W]
        # Handle edge case where batch dimension might be missing
        if x.dim() == 3:
            x = x.unsqueeze(0)
        elif x.dim() != 4:
            raise ValueError(f"Expected input to be 3D or 4D, got {x.dim()}D with shape {x.shape}")

        # Save original for residual connection
        x_original = x.clone()

        # Channel adaptation if needed (for BiformerBlock)
        if self.channel_adapter is not None:
            current_channels = x.size(1)
            if current_channels != self.enhance_channels:
                x = self.channel_adapter(x)

        # Apply enhancement modules based on switches
        if self.use_biformer and self.use_conv_swin_merge:
            # Both modules enabled: parallel branches with weighted fusion
            # This matches train_all.py
            x_expanded = x.clone()

            # Branch 1: BiformerBlock enhancement
            branch1 = self.biformer_block(x_expanded)
            branch1 = branch1 + x_expanded  # Residual connection

            # Branch 2: ConvSwinMerge enhancement
            branch2 = self.conv_swin_merge(x_expanded)

            # Fuse two branches with weighted combination (0.6 * branch1 + 0.4 * branch2)
            x_enhanced = 0.6 * branch1 + 0.4 * branch2

            # Keep enhanced channels (don't compress back) for proj layer compatibility
            # The proj layer expects feature_dim channels
            x_out = x_enhanced

        elif self.use_biformer:
            # Only BiformerBlock enabled: matches train_merge.py
            x_expanded = x.clone()

            # BiformerBlock enhancement
            x_enhanced = self.biformer_block(x_expanded)
            x_enhanced = x_enhanced + x_expanded  # Residual connection

            # Keep enhanced channels (don't compress back) for proj layer compatibility
            x_out = x_enhanced

        elif self.use_conv_swin_merge:
            # Only ConvSwinMerge enabled: matches train_tr.py
            # ConvSwinMerge works directly on input (no channel expansion needed)
            x_enhanced = self.conv_swin_merge(x)

            # Final residual connection
            x_out = x_enhanced + x_original

        else:
            # No enhancement modules: just pass through
            x_out = x

        # Final projection
        x_out = self.proj(x_out)

        # Classification head
        output = self.cls_seg(x_out)
        return output
