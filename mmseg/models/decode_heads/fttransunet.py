# Ported from SSRS-main/FTransUNet (vitcross_seg_modeling.py + vit_seg_modeling_resnet_skip.py).
import logging
import math
from collections import OrderedDict
from os.path import join as pjoin

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d, Dropout, LayerNorm, Linear, Softmax

from mmcv.utils import ConfigDict

from ..builder import HEADS
from .decode_head import BaseDecodeHead

logger = logging.getLogger(__name__)

ATTENTION_Q = 'MultiHeadDotProductAttention_1/query'
ATTENTION_K = 'MultiHeadDotProductAttention_1/key'
ATTENTION_V = 'MultiHeadDotProductAttention_1/value'
ATTENTION_OUT = 'MultiHeadDotProductAttention_1/out'
FC_0 = 'MlpBlock_3/Dense_0'
FC_1 = 'MlpBlock_3/Dense_1'
ATTENTION_NORM = 'LayerNorm_0'
MLP_NORM = 'LayerNorm_2'


def _np2th(weights, conv=False):
    import numpy as np
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


def _swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {'gelu': F.gelu, 'relu': F.relu, 'swish': _swish}


# ---------------------------------------------------------------------------
# ResNet stem + fusion (SSRS vit_seg_modeling_resnet_skip.FuseResNetV2)
# ---------------------------------------------------------------------------
class _SqueezeAndExcitation(nn.Module):
    def __init__(self, channel, reduction=16, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1),
            activation,
            nn.Conv2d(channel // reduction, channel, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = self.fc(w)
        return x * w


class _SqueezeAndExciteFusionAdd(nn.Module):
    def __init__(self, channels_in, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.se_rgb = _SqueezeAndExcitation(channels_in, activation=activation)
        self.se_depth = _SqueezeAndExcitation(channels_in, activation=activation)

    def forward(self, rgb, depth):
        rgb = self.se_rgb(rgb)
        depth = self.se_depth(depth)
        return rgb + depth


class _StdConv2d(nn.Conv2d):
    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(
            x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


def _conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return _StdConv2d(
        cin, cout, kernel_size=3, stride=stride, padding=1, bias=bias, groups=groups)


def _conv1x1(cin, cout, stride=1, bias=False):
    return _StdConv2d(
        cin, cout, kernel_size=1, stride=stride, padding=0, bias=bias)


class _PreActBottleneck(nn.Module):
    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4
        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = _conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = _conv3x3(cmid, cmid, stride, bias=False)
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = _conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            self.downsample = _conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return self.relu(residual + y)

    def load_from(self, weights, n_block, n_unit):
        dev, dt = self.conv1.weight.device, self.conv1.weight.dtype

        def t(x, conv=False):
            return _np2th(x, conv=conv).to(device=dev, dtype=dt)

        conv1_weight = t(weights[pjoin(n_block, n_unit, 'conv1/kernel')], True)
        conv2_weight = t(weights[pjoin(n_block, n_unit, 'conv2/kernel')], True)
        conv3_weight = t(weights[pjoin(n_block, n_unit, 'conv3/kernel')], True)
        gn1_weight = t(weights[pjoin(n_block, n_unit, 'gn1/scale')])
        gn1_bias = t(weights[pjoin(n_block, n_unit, 'gn1/bias')])
        gn2_weight = t(weights[pjoin(n_block, n_unit, 'gn2/scale')])
        gn2_bias = t(weights[pjoin(n_block, n_unit, 'gn2/bias')])
        gn3_weight = t(weights[pjoin(n_block, n_unit, 'gn3/scale')])
        gn3_bias = t(weights[pjoin(n_block, n_unit, 'gn3/bias')])
        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)
        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))
        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))
        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))
        if hasattr(self, 'downsample'):
            proj_conv_weight = t(weights[pjoin(n_block, n_unit, 'conv_proj/kernel')], True)
            proj_gn_weight = t(weights[pjoin(n_block, n_unit, 'gn_proj/scale')])
            proj_gn_bias = t(weights[pjoin(n_block, n_unit, 'gn_proj/bias')])
            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))


class _FuseResNetV2(nn.Module):
    def __init__(self, block_units, width_factor):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width
        self.activation = nn.ReLU(inplace=True)
        self.root = nn.Sequential(OrderedDict([
            ('conv', _StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
        ]))
        self.rootd = nn.Sequential(OrderedDict([
            ('conv', _StdConv2d(1, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
        ]))
        self.se_layer0 = _SqueezeAndExciteFusionAdd(64, activation=self.activation)
        self.se_layer1 = _SqueezeAndExciteFusionAdd(256, activation=self.activation)
        self.se_layer2 = _SqueezeAndExciteFusionAdd(512, activation=self.activation)
        self.se_layer3 = _SqueezeAndExciteFusionAdd(1024, activation=self.activation)
        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                [(f'unit{i:d}', _PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width))
                 for i in range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(
                    cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                [(f'unit{i:d}', _PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2))
                 for i in range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(
                    cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                [(f'unit{i:d}', _PreActBottleneck(
                    cin=width * 16, cout=width * 16, cmid=width * 4))
                 for i in range(2, block_units[2] + 1)],
            ))),
        ]))
        self.bodyd = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                [(f'unit{i:d}', _PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width))
                 for i in range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(
                    cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                [(f'unit{i:d}', _PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2))
                 for i in range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', _PreActBottleneck(
                    cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                [(f'unit{i:d}', _PreActBottleneck(
                    cin=width * 16, cout=width * 16, cmid=width * 4))
                 for i in range(2, block_units[2] + 1)],
            ))),
        ]))

    def forward(self, x, y):
        SE = True
        features = []
        b, c, in_size, _ = x.size()
        x = self.root(x)
        y = self.rootd(y)
        if SE:
            x = self.se_layer0(x, y)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        y = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(y)
        for i in range(len(self.body) - 1):
            x = self.body[i](x)
            y = self.bodyd[i](y)
            if SE:
                if i == 0:
                    x = self.se_layer1(x, y)
                if i == 1:
                    x = self.se_layer2(x, y)
            right_size = int(in_size / 4 / (i + 1))
            if x.size()[2] != right_size:
                pad = right_size - x.size()[2]
                assert 0 < pad < 3, f'x {x.size()} should {right_size}'
                feat = torch.zeros((b, x.size(1), right_size, right_size), device=x.device)
                feat[:, :, 0:x.size(2), 0:x.size(3)] = x
            else:
                feat = x
            features.append(feat)
        x = self.body[-1](x)
        y = self.bodyd[-1](y)
        if SE:
            x = self.se_layer3(x, y)
        return x, y, features[::-1]


# ---------------------------------------------------------------------------
# Transformer (SSRS vitcross_seg_modeling)
# ---------------------------------------------------------------------------
class _Attention(nn.Module):
    def __init__(self, config, vis, mode=None):
        super().__init__()
        self.vis = vis
        self.mode = mode
        self.num_attention_heads = config.transformer['num_heads']
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        hs = config.hidden_size
        self.query = Linear(hs, self.all_head_size)
        self.key = Linear(hs, self.all_head_size)
        self.value = Linear(hs, self.all_head_size)
        self.out = Linear(hs, hs)
        dr = config.transformer['attention_dropout_rate']
        self.attn_dropout = Dropout(dr)
        self.proj_dropout = Dropout(dr)
        self.queryd = Linear(hs, self.all_head_size)
        self.keyd = Linear(hs, self.all_head_size)
        self.valued = Linear(hs, self.all_head_size)
        self.outd = Linear(hs, hs)
        if self.mode == 'mba':
            self.w11 = nn.Parameter(torch.tensor(0.5))
            self.w12 = nn.Parameter(torch.tensor(0.5))
            self.w21 = nn.Parameter(torch.tensor(0.5))
            self.w22 = nn.Parameter(torch.tensor(0.5))
        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_statesx, hidden_statesy):
        mixed_query_layer = self.query(hidden_statesx)
        mixed_key_layer = self.key(hidden_statesx)
        mixed_value_layer = self.value(hidden_statesx)
        mixed_queryd_layer = self.queryd(hidden_statesy)
        mixed_keyd_layer = self.keyd(hidden_statesy)
        mixed_valued_layer = self.valued(hidden_statesy)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        queryd_layer = self.transpose_for_scores(mixed_queryd_layer)
        keyd_layer = self.transpose_for_scores(mixed_keyd_layer)
        valued_layer = self.transpose_for_scores(mixed_valued_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        sh = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*sh)
        attention_sx = self.out(context_layer)
        attention_sx = self.proj_dropout(attention_sx)

        attention_scores = torch.matmul(queryd_layer, keyd_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, valued_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        sh = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*sh)
        attention_sy = self.outd(context_layer)
        attention_sy = self.proj_dropout(attention_sy)

        if self.mode == 'mba':
            attention_scores = torch.matmul(query_layer, keyd_layer.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            attention_probs = self.softmax(attention_scores)
            weights = attention_probs if self.vis else None
            attention_probs = self.attn_dropout(attention_probs)
            context_layer = torch.matmul(attention_probs, valued_layer)
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            sh = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*sh)
            attention_cx = self.out(context_layer)
            attention_cx = self.proj_dropout(attention_cx)

            attention_scores = torch.matmul(queryd_layer, key_layer.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            attention_probs = self.softmax(attention_scores)
            weights = attention_probs if self.vis else None
            attention_probs = self.attn_dropout(attention_probs)
            context_layer = torch.matmul(attention_probs, value_layer)
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            sh = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*sh)
            attention_cy = self.outd(context_layer)
            attention_cy = self.proj_dropout(attention_cy)

            attention_sx = self.w11 * attention_sx + self.w12 * attention_cx
            attention_sy = self.w21 * attention_sy + self.w22 * attention_cy

        return attention_sx, attention_sy, weights


class _Mlp(nn.Module):
    def __init__(self, config):
        super().__init__()
        hs = config.hidden_size
        md = config.transformer['mlp_dim']
        self.fc1 = Linear(hs, md)
        self.fc2 = Linear(md, hs)
        self.act_fn = ACT2FN['gelu']
        self.dropout = Dropout(config.transformer['dropout_rate'])
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


def _pair(x):
    return x if isinstance(x, tuple) else (x, x)


class _Embeddings(nn.Module):
    def __init__(self, config, img_size, in_channels=3):
        super().__init__()
        self.hybrid = None
        self.config = config
        img_size = _pair(img_size)
        patches = config.patches
        if patches.get('grid') is not None:
            grid_size = patches['grid']
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
            n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])
            self.hybrid = True
        else:
            patch_size = _pair(patches['size'])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False
        if self.hybrid:
            layers = config.resnet['num_layers']
            wf = config.resnet['width_factor']
            self.hybrid_model = _FuseResNetV2(block_units=layers, width_factor=wf)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(
            in_channels, config.hidden_size, kernel_size=patch_size, stride=patch_size)
        self.patch_embeddingsd = Conv2d(
            in_channels, config.hidden_size, kernel_size=patch_size, stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))
        self.dropout = Dropout(config.transformer['dropout_rate'])

    def forward(self, x, y):
        # SSRS train tensors are [B, H, W]; mmseg `_split_modal` is already [B, 1, H, W].
        if y.dim() == 3:
            y = y.unsqueeze(1)
        if self.hybrid:
            x, y, features = self.hybrid_model(x, y)
        else:
            features = None
        x = self.patch_embeddings(x)
        y = self.patch_embeddingsd(y)
        x = x.flatten(2).transpose(-1, -2)
        y = y.flatten(2).transpose(-1, -2)
        embeddingsx = x + self.position_embeddings
        embeddingsx = self.dropout(embeddingsx)
        embeddingsy = y + self.position_embeddings
        embeddingsy = self.dropout(embeddingsy)
        return embeddingsx, embeddingsy, features


class _Block(nn.Module):
    def __init__(self, config, vis, mode=None):
        super().__init__()
        hs = config.hidden_size
        self.hidden_size = hs
        self.attention_norm = LayerNorm(hs, eps=1e-6)
        self.attention_normd = LayerNorm(hs, eps=1e-6)
        self.ffn_norm = LayerNorm(hs, eps=1e-6)
        self.ffn_normd = LayerNorm(hs, eps=1e-6)
        self.ffn = _Mlp(config)
        self.ffnd = _Mlp(config)
        self.attn = _Attention(config, vis, mode=mode)

    def forward(self, x, y):
        hx, hy = x, y
        x = self.attention_norm(x)
        y = self.attention_normd(y)
        x, y, weights = self.attn(x, y)
        x = x + hx
        y = y + hy
        hx, hy = x, y
        x = self.ffn_norm(x)
        y = self.ffn_normd(y)
        x = self.ffn(x)
        y = self.ffnd(y)
        x = x + hx
        y = y + hy
        return x, y, weights

    def load_from(self, weights, n_block):
        ROOT = f'Transformer/encoderblock_{n_block}'
        hs = self.hidden_size
        dev, dt = self.attn.query.weight.device, self.attn.query.weight.dtype

        def tn(x):
            return _np2th(x).to(device=dev, dtype=dt)

        query_weight = tn(weights[pjoin(ROOT, ATTENTION_Q, 'kernel')]).view(hs, hs).t()
        key_weight = tn(weights[pjoin(ROOT, ATTENTION_K, 'kernel')]).view(hs, hs).t()
        value_weight = tn(weights[pjoin(ROOT, ATTENTION_V, 'kernel')]).view(hs, hs).t()
        out_weight = tn(weights[pjoin(ROOT, ATTENTION_OUT, 'kernel')]).view(hs, hs).t()
        query_bias = tn(weights[pjoin(ROOT, ATTENTION_Q, 'bias')]).view(-1)
        key_bias = tn(weights[pjoin(ROOT, ATTENTION_K, 'bias')]).view(-1)
        value_bias = tn(weights[pjoin(ROOT, ATTENTION_V, 'bias')]).view(-1)
        out_bias = tn(weights[pjoin(ROOT, ATTENTION_OUT, 'bias')]).view(-1)
        self.attn.query.weight.copy_(query_weight)
        self.attn.key.weight.copy_(key_weight)
        self.attn.value.weight.copy_(value_weight)
        self.attn.out.weight.copy_(out_weight)
        self.attn.query.bias.copy_(query_bias)
        self.attn.key.bias.copy_(key_bias)
        self.attn.value.bias.copy_(value_bias)
        self.attn.out.bias.copy_(out_bias)
        self.attn.queryd.weight.copy_(query_weight)
        self.attn.keyd.weight.copy_(key_weight)
        self.attn.valued.weight.copy_(value_weight)
        self.attn.outd.weight.copy_(out_weight)
        self.attn.queryd.bias.copy_(query_bias)
        self.attn.keyd.bias.copy_(key_bias)
        self.attn.valued.bias.copy_(value_bias)
        self.attn.outd.bias.copy_(out_bias)

        mlp_w0 = tn(weights[pjoin(ROOT, FC_0, 'kernel')]).t()
        mlp_w1 = tn(weights[pjoin(ROOT, FC_1, 'kernel')]).t()
        mlp_b0 = tn(weights[pjoin(ROOT, FC_0, 'bias')]).t()
        mlp_b1 = tn(weights[pjoin(ROOT, FC_1, 'bias')]).t()
        self.ffn.fc1.weight.copy_(mlp_w0)
        self.ffn.fc2.weight.copy_(mlp_w1)
        self.ffn.fc1.bias.copy_(mlp_b0)
        self.ffn.fc2.bias.copy_(mlp_b1)
        self.ffnd.fc1.weight.copy_(mlp_w0)
        self.ffnd.fc2.weight.copy_(mlp_w1)
        self.ffnd.fc1.bias.copy_(mlp_b0)
        self.ffnd.fc2.bias.copy_(mlp_b1)
        self.attention_norm.weight.copy_(tn(weights[pjoin(ROOT, ATTENTION_NORM, 'scale')]))
        self.attention_norm.bias.copy_(tn(weights[pjoin(ROOT, ATTENTION_NORM, 'bias')]))
        self.attention_normd.weight.copy_(tn(weights[pjoin(ROOT, ATTENTION_NORM, 'scale')]))
        self.attention_normd.bias.copy_(tn(weights[pjoin(ROOT, ATTENTION_NORM, 'bias')]))
        self.ffn_normd.weight.copy_(tn(weights[pjoin(ROOT, MLP_NORM, 'scale')]))
        self.ffn_normd.bias.copy_(tn(weights[pjoin(ROOT, MLP_NORM, 'bias')]))
        self.ffn_norm.weight.copy_(tn(weights[pjoin(ROOT, MLP_NORM, 'scale')]))
        self.ffn_norm.bias.copy_(tn(weights[pjoin(ROOT, MLP_NORM, 'bias')]))


class _Encoder(nn.Module):
    def __init__(self, config, vis):
        super().__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.encoder_normd = LayerNorm(config.hidden_size, eps=1e-6)
        n = config.transformer['num_layers']
        for i in range(n):
            mode = 'sa' if (i < 3 or i > 8) else 'mba'
            self.layer.append(_Block(config, vis, mode=mode))

    def forward(self, hidden_statesx, hidden_statesy):
        attn_weights = []
        for layer_block in self.layer:
            hidden_statesx, hidden_statesy, w = layer_block(hidden_statesx, hidden_statesy)
            if self.vis:
                attn_weights.append(w)
        encodedx = self.encoder_norm(hidden_statesx)
        encodedy = self.encoder_normd(hidden_statesy)
        return encodedx, encodedy, attn_weights


class _Transformer(nn.Module):
    def __init__(self, config, img_size, vis):
        super().__init__()
        self.embeddings = _Embeddings(config, img_size=img_size)
        self.encoder = _Encoder(config, vis)

    def forward(self, input_ids, dsm_ids):
        ex, ey, features = self.embeddings(input_ids, dsm_ids)
        encodedx, encodedy, attn_weights = self.encoder(ex, ey)
        return encodedx, encodedy, attn_weights, features


class _Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            bias=not use_batchnorm)
        relu = nn.ReLU(inplace=True)
        bn = nn.BatchNorm2d(out_channels)
        super().__init__(conv, bn, relu)


class _DecoderBlockCup(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels=0, use_batchnorm=True):
        super().__init__()
        self.conv1 = _Conv2dReLU(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1,
            use_batchnorm=use_batchnorm)
        self.conv2 = _Conv2dReLU(
            out_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        return self.conv2(x)


class _DecoderCup(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        head_channels = 512
        self.conv_more = _Conv2dReLU(
            config.hidden_size, head_channels, kernel_size=3, padding=1, use_batchnorm=True)
        decoder_channels = tuple(config.decoder_channels)
        in_channels = [head_channels] + list(decoder_channels[:-1])
        out_channels = decoder_channels
        if self.config.n_skip != 0:
            skip_channels = list(self.config.skip_channels)
            for i in range(4 - self.config.n_skip):
                skip_channels[3 - i] = 0
        else:
            skip_channels = [0, 0, 0, 0]
        blocks = [
            _DecoderBlockCup(inc, outc, sk)
            for inc, outc, sk in zip(in_channels, out_channels, skip_channels)
        ]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, hidden_states, features=None):
        B, n_patch, hidden = hidden_states.size()
        h = w = int(math.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1).contiguous().view(B, hidden, h, w)
        x = self.conv_more(x)
        for i, decoder_block in enumerate(self.blocks):
            if features is not None:
                skip = features[i] if (i < self.config.n_skip) else None
            else:
                skip = None
            x = decoder_block(x, skip=skip)
        return x


class _VisionTransformerSSRS(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, vis=False):
        super().__init__()
        self.num_classes = num_classes
        self.classifier = config.classifier
        self.transformer = _Transformer(config, img_size, vis)
        self.decoder = _DecoderCup(config)
        self.config = config

    def forward(self, x, y):
        ex, ey, _, features = self.transformer(x, y)
        fused = ex + ey
        return self.decoder(fused, features)


def _resize_posemb(posemb, posemb_new):
    dev, dt = posemb_new.device, posemb_new.dtype
    posemb = posemb.to(device=dev, dtype=dt)
    if posemb.size() == posemb_new.size():
        return posemb
    if posemb.size(1) - 1 == posemb_new.size(1):
        return posemb[:, 1:]
    logger.info('load_pretrained: resized variant: %s to %s', posemb.size(), posemb_new.size())
    ntok_new = posemb_new.size(1)
    posemb_cpu = posemb.squeeze(0)
    if posemb_cpu.size(0) == ntok_new + 1:
        posemb_grid = posemb_cpu[1:]
    else:
        posemb_grid = posemb_cpu
    gs_old = int(math.sqrt(len(posemb_grid)))
    gs_new = int(math.sqrt(ntok_new))
    print(f'load_pretrained: grid-size from {gs_old} to {gs_new}')
    c = posemb_grid.size(-1)
    g = posemb_grid.view(gs_old, gs_old, c).permute(2, 0, 1).unsqueeze(0)
    g = F.interpolate(g, size=(gs_new, gs_new), mode='bilinear', align_corners=False)
    g = g.squeeze(0).permute(1, 2, 0).reshape(1, gs_new * gs_new, c)
    return g.to(device=dev, dtype=dt)


@HEADS.register_module()
class FTransUNet(BaseDecodeHead):
    """SSRS FTransUNet: FuseResNet-V2 RGB/DSM + ViT-B dual encoder (SA/MBA) + UNet decoder."""

    def __init__(
            self,
            in_channels=6,
            rgb_channels=3,
            dsm_channels=1,
            img_size=256,
            decoder_channels=(256, 128, 64, 16),
            skip_channels=(512, 256, 64, 16),
            n_skip=3,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            num_layers=12,
            attention_dropout_rate=0.0,
            dropout_rate=0.1,
            resnet_num_layers=(3, 4, 9),
            resnet_width_factor=1,
            pretrained_npz=None,
            align_corners=False,
            **kwargs):
        # Old FTransUNet config keys (pre-SSRS port) — BaseDecodeHead does not accept these.
        for _legacy in ('patch_size', 'embed_dim'):
            kwargs.pop(_legacy, None)
        last_dec = decoder_channels[-1]
        super().__init__(
            in_channels=in_channels,
            channels=last_dec,
            align_corners=align_corners,
            **kwargs)
        self.rgb_channels = rgb_channels
        self.dsm_channels = dsm_channels
        self.img_size = img_size
        self.pretrained_npz = pretrained_npz

        patches = ConfigDict({'grid': (16, 16)})
        transformer = ConfigDict(
            dict(
                mlp_dim=mlp_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                attention_dropout_rate=attention_dropout_rate,
                dropout_rate=dropout_rate))
        resnet = ConfigDict(
            dict(num_layers=resnet_num_layers, width_factor=resnet_width_factor))
        vit_cfg = ConfigDict(
            dict(
                patches=patches,
                hidden_size=hidden_size,
                transformer=transformer,
                resnet=resnet,
                decoder_channels=decoder_channels,
                skip_channels=list(skip_channels),
                n_skip=n_skip,
                classifier='seg',
                n_classes=self.num_classes))
        self.vit = _VisionTransformerSSRS(vit_cfg, img_size=img_size, num_classes=self.num_classes)
        self.conv_seg = nn.Conv2d(last_dec, self.out_channels, kernel_size=3, padding=1)
        if pretrained_npz is not None:
            import numpy as np
            self.load_from_ssrs(np.load(pretrained_npz))

    def load_from_ssrs(self, weights):
        import numpy as np

        emb = self.vit.transformer.embeddings
        with torch.no_grad():
            w = emb.patch_embeddings.weight
            emb.patch_embeddings.weight.copy_(_np2th(weights['embedding/kernel'], conv=True).to(w))
            b = emb.patch_embeddings.bias
            emb.patch_embeddings.bias.copy_(_np2th(weights['embedding/bias']).to(b))
            emb.patch_embeddingsd.weight.copy_(_np2th(weights['embedding/kernel'], conv=True).to(w))
            emb.patch_embeddingsd.bias.copy_(_np2th(weights['embedding/bias']).to(b))
            enc = self.vit.transformer.encoder
            enc.encoder_norm.weight.copy_(_np2th(weights['Transformer/encoder_norm/scale']).to(enc.encoder_norm.weight))
            enc.encoder_norm.bias.copy_(_np2th(weights['Transformer/encoder_norm/bias']).to(enc.encoder_norm.bias))
            enc.encoder_normd.weight.copy_(_np2th(weights['Transformer/encoder_norm/scale']).to(enc.encoder_normd.weight))
            enc.encoder_normd.bias.copy_(_np2th(weights['Transformer/encoder_norm/bias']).to(enc.encoder_normd.bias))
            posemb = _np2th(weights['Transformer/posembed_input/pos_embedding'])
            if posemb.dim() == 2:
                posemb = posemb.unsqueeze(0)
            pe_new = emb.position_embeddings
            posemb_t = _resize_posemb(posemb, pe_new)
            emb.position_embeddings.copy_(posemb_t)

            for uname, unit in enc.layer.named_children():
                unit.load_from(weights, n_block=uname)

            if emb.hybrid:
                hy = emb.hybrid_model
                ws = weights['conv_root/kernel']
                hy.root.conv.weight.copy_(_np2th(ws, conv=True).to(hy.root.conv.weight))
                ws_mean = np.expand_dims(np.mean(ws, axis=2), axis=2)
                hy.rootd.conv.weight.copy_(_np2th(ws_mean, conv=True).to(hy.rootd.conv.weight))
                gn_w = _np2th(weights['gn_root/scale']).view(-1).to(hy.root.gn.weight)
                gn_b = _np2th(weights['gn_root/bias']).view(-1).to(hy.root.gn.bias)
                hy.root.gn.weight.copy_(gn_w)
                hy.root.gn.bias.copy_(gn_b)
                hy.rootd.gn.weight.copy_(gn_w)
                hy.rootd.gn.bias.copy_(gn_b)
                for bname, block in hy.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(weights, n_block=bname, n_unit=uname)
                for bname, block in hy.bodyd.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(weights, n_block=bname, n_unit=uname)
        logger.info('FTransUNet: loaded SSRS ViT+R50 npz (decoder/seg head still random).')

    def _split_modal(self, x):
        rgb = x[:, :self.rgb_channels, :, :]
        if self.dsm_channels == 1:
            dsm = x[:, self.rgb_channels:self.rgb_channels + 1, :, :]
            if dsm.shape[1] == 0:
                dsm = x.mean(dim=1, keepdim=True)
        else:
            dsm = x[:, self.rgb_channels:self.rgb_channels + self.dsm_channels, :, :]
        return rgb, dsm

    def forward(self, inputs):
        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        h, w = x.shape[-2:]
        rgb, dsm = self._split_modal(x)
        feat = self.vit(rgb, dsm)
        if feat.shape[2] != h or feat.shape[3] != w:
            feat = F.interpolate(
                feat, size=(h, w), mode='bilinear', align_corners=self.align_corners)
        return self.cls_seg(feat)
