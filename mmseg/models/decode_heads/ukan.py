import torch
import torch.nn.functional as F
import math
import numpy as np
from ..builder import HEADS
from .decode_head import BaseDecodeHead

# 在 KANLinear 层中，B样条插值用于对输入特征进行非线性建模，并且这些插值函数是可学习的。这意味着通过训练，
# 模型不仅可以调整传统的线性权重（如全连接层中的权重），还可以通过训练样条函数的控制点，进一步增强模型的非线性表达能力。

# 自定义线性层，通过对输入特征进行基于网格的插值来建模复杂的非线性关系
class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,  # 样条网格的数量，用于样条插值，即分成多少个区间
        spline_order=3, # 样条的阶数，样条基函数的多项式阶数，阶数越高，样条的平滑性越好，但计算复杂度也更高。
        scale_noise=0.1, # 缩放噪声
        scale_base=1.0, # 基础缩放
        scale_spline=1.0, # 分段多项式的缩放
        enable_standalone_scale_spline=True, # 是否启用独立的样条缩放权重
        base_activation=torch.nn.SiLU, # 基础激活函数，默认为SiLU
        grid_eps=0.02, # 网格更新时的平滑系数
        grid_range=[-1, 1], # 网格范围
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # 创建网格
        h = (grid_range[1] - grid_range[0]) / grid_size # 计算每个网格的间隔 h = 0.4
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            #  expand 把一维张量扩展到二维，重复了 in_features 次
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)
        # 基础线性权重，用于处理输入 x 的线性部分
        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        # 样条插值的权重，定义每个输出特征如何从 B 样条插值中构造
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    # 通过最小二乘法求解样条插值的系数
    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    # 将输入首先通过线性变换，然后通过 B样条插值进行进一步处理，最终将两者结果结合。
    def forward(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        return base_output + spline_output

    @torch.no_grad()
    # 在每次前向传播时，可以通过 update_grid 方法对网格进行自适应更新，使得网格能够更好地拟合输入数据的分布
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    # 计算正则化损失，包含基于样条权重的 L1 正则化和熵损失，旨在限制样条权重的大小，从而避免模型过拟合。
    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


# KAN 是一个包含多个 KANLinear 层的网络，每一层都继承了 KANLinear 的特性
# KAN 模型的架构可以看作是一个多层的非线性特征变换模型，其中每一层都是一个 KANLinear 层，该层结合了传统的线性层和样条插值
class KAN(torch.nn.Module):
    def __init__(
        self,
        # layers_hidden 中的每个元素表示对应层的 输入和输出特征数。
        # 假设 layers_hidden 传入的是一个列表 [64, 128, 256]，那么网络的结构可以理解为： KAN网络中会有两个KANLinear层
        # 输入层：输入的特征数为 64。
        # 第一层隐藏层：接收 64 个输入特征，输出 128 个特征。
        # 第二层隐藏层：接收 128 个输入特征，输出 256 个特征。
        layers_hidden,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KAN, self).__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        # 通过ModuleList来创建一个容器，专门用于存储和管理神经网络模块（层）
        self.layers = torch.nn.ModuleList()
        # 这一行使用 zip() 函数将 layers_hidden 列表中的元素两两配对。
        # 例如，如果 layers_hidden = [64, 128, 256]，zip(layers_hidden, layers_hidden[1:]) 会生成一个 (64, 128) 和 (128, 256) 的配对。
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]): # layers_hidden 中的每个元素和 layers_hidden[1:] 中对应位置的元素配对。
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False):
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )


import torch
import torchvision
from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt

import timm
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import types
import math
from abc import ABCMeta, abstractmethod
# from mmcv.cnn import ConvModule
from pdb import set_trace as st
from torch.nn import init


# 论文中仅仅KANLayer的操作，包括三层KAN，以及每层KAN之后的深度可卷积分离
# act_layer激活函数
class KANLayer(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., no_kan=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features

        grid_size = 5
        spline_order = 3
        scale_noise = 0.1
        scale_base = 1.0
        scale_spline = 1.0
        base_activation = torch.nn.SiLU
        grid_eps = 0.02
        grid_range = [-1, 1]

        # 使用三层KANlinear
        if not no_kan:
            self.fc1 = KANLinear(
                in_features,
                hidden_features,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation,
                grid_eps=grid_eps,
                grid_range=grid_range,
            )
            self.fc2 = KANLinear(
                hidden_features,
                out_features,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation,
                grid_eps=grid_eps,
                grid_range=grid_range,
            )
            self.fc3 = KANLinear(
                hidden_features,
                out_features,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation,
                grid_eps=grid_eps,
                grid_range=grid_range,
            )
            # # TODO
            # self.fc4 = KANLinear(
            #             hidden_features,
            #             out_features,
            #             grid_size=grid_size,
            #             spline_order=spline_order,
            #             scale_noise=scale_noise,
            #             scale_base=scale_base,
            #             scale_spline=scale_spline,
            #             base_activation=base_activation,
            #             grid_eps=grid_eps,
            #             grid_range=grid_range,
            #         )

        else:
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.fc3 = nn.Linear(hidden_features, out_features)

        # TODO
        # self.fc1 = nn.Linear(in_features, hidden_features)

        # 进行深度卷积
        self.dwconv_1 = DW_bn_relu(hidden_features)
        self.dwconv_2 = DW_bn_relu(hidden_features)
        self.dwconv_3 = DW_bn_relu(hidden_features)

        # # TODO
        # self.dwconv_4 = DW_bn_relu(hidden_features)

        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)  # 遍历所有子模块，并初始化它们的权重

    # 初始化权重
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):  # 线性层权重
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):  # 卷积层权重
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        # pdb.set_trace()
        B, N, C = x.shape

        x = self.fc1(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_1(x, H, W)
        x = self.fc2(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_2(x, H, W)
        x = self.fc3(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_3(x, H, W)

        # # TODO
        # x = x.reshape(B,N,C).contiguous()
        # x = self.dwconv_4(x, H, W)

        return x


# KANBlock中包含KAN层和深度卷积层，不包含patch_embedding,这个是单独操作的
class KANBlock(nn.Module):
    def __init__(self, dim, drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, no_kan=False):
        super().__init__()
        # drop_path防止过拟合
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim)

        self.layer = KANLayer(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop,
                              no_kan=no_kan)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        # 残差连接
        x = x + self.drop_path(self.layer(self.norm2(x), H, W))

        return x


# 深度卷积
class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x


# KANLayer中的深度可卷积分离
class DW_bn_relu(nn.Module):
    def __init__(self, dim=768):
        super(DW_bn_relu, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.bn = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = x.flatten(2).transpose(1, 2)

        return x


# patch Embedding
class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        # patch_embed3 = PatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])
        # img_size = 56 ，in_chans = 256 embed_dim = 320
        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]  # h=18  w=18
        self.num_patches = self.H * self.W  # 324
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))  # k = 3 s = 2 p = 1
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        # 送进来的x [4,256,28,28]
        x = self.proj(x)  # [4,256,14,14]
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # 从第二个维度开始展平 [4,196,320]
        x = self.norm(x)

        return x, H, W


# 编码器卷积块， 卷积 + 归一化 + relu
class ConvLayer(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvLayer, self).__init__()
        self.conv = nn.Sequential(
            # k为3，p为1，卷积后HW不变，通道改变，下采样通过最大池化操作实现，上采样通过双线性插值实现
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


# 解码器卷积块
class D_ConvLayer(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(D_ConvLayer, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)

class SaELayer(nn.Module):
    def __init__(self, in_channel, reduction=2):
        super(SaELayer, self).__init__()
        assert in_channel >= reduction and in_channel % reduction == 0, 'invalid in_channel in SaElayer'
        self.reduction = reduction
        self.cardinality = 4
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # cardinality 1
        self.fc1 = nn.Sequential(
            nn.Linear(in_channel, in_channel // self.reduction, bias=False),
            nn.ReLU(inplace=True)
        )
        # cardinality 2
        self.fc2 = nn.Sequential(
            nn.Linear(in_channel, in_channel // self.reduction, bias=False),
            nn.ReLU(inplace=True)
        )
        # cardinality 3
        self.fc3 = nn.Sequential(
            nn.Linear(in_channel, in_channel // self.reduction, bias=False),
            nn.ReLU(inplace=True)
        )
        # cardinality 4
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
        y1 = self.fc1(y)
        y2 = self.fc2(y)
        y3 = self.fc3(y)
        y4 = self.fc4(y)
        y_concate = torch.cat([y1, y2, y3, y4], dim=1)
        y_ex_dim = self.fc(y_concate).view(b, c, 1, 1)

        return x * y_ex_dim.expand_as(x)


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
        # self.bn1 = SyncBatchNorm(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        # y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return a_w * a_h


class ConvSwinMerge(nn.Module):
    def __init__(self, inp, oup):
        super(ConvSwinMerge, self).__init__()
        self.inp = inp
        self.oup = oup
        # CoordAtt output should match input channels for residual connection
        self.coord_att = CoordAtt(inp, inp)
        self.conv = nn.Sequential(
            nn.Conv2d(inp, oup, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(oup),
            nn.ReLU(inplace=True),
        )
        self.sae = SaELayer(oup)
        # Projection layer for handling channel mismatch (lazy initialization)
        self._proj = None

    def forward(self, x):
        # Get actual input channels
        actual_inp = x.shape[1]
        
        # Handle channel mismatch with projection layer
        if actual_inp != self.inp:
            if self._proj is None:
                self._proj = nn.Conv2d(actual_inp, self.inp, kernel_size=1).to(x.device)
            x = self._proj(x)
        
        out = self.coord_att(x) + x
        out = self.conv(out)
        # For residual connection after conv, need to handle channel mismatch
        if out.shape[1] == x.shape[1]:
            # If channels match, add residual connection
            out = out + x
        # Otherwise, just use conv output without residual
        out = self.sae(out)
        return out



@HEADS.register_module()
class UKAN(BaseDecodeHead):
    def __init__(self, img_size=256, patch_size=16, in_chans=3, embed_dims=[256, 320, 512], no_kan=False,
                 drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, depths=[1, 1, 1], da=False, tr=False, **kwargs):
        super(UKAN, self).__init__(**kwargs)
        kan_input_dim = embed_dims[0]

        self.encoder1 = ConvLayer(in_chans, kan_input_dim // 8)
        self.encoder2 = ConvLayer(kan_input_dim // 8, kan_input_dim // 4)
        self.encoder3 = ConvLayer(kan_input_dim // 4, kan_input_dim)  # 三层卷积之后输出的通道为kan_input_dim 256

        # 编码器的norm
        self.norm3 = norm_layer(embed_dims[1])  # 320
        self.norm4 = norm_layer(embed_dims[2])  # 512

        # 解码器的norm
        self.dnorm3 = norm_layer(embed_dims[1])  # 320
        self.dnorm4 = norm_layer(embed_dims[0])  # 256

        # drop_path_rate: 随机深度（Drop Path）率，这是一种正则化技术，通过随机丢弃某些网络路径来增强模型的泛化能力。
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 编码器的两个KANBlock，每个block中只含有一个KANBlock
        self.block1 = nn.ModuleList([KANBlock(
            dim=embed_dims[1],
            drop=drop_rate, drop_path=dpr[0], norm_layer=norm_layer
        )])

        self.block2 = nn.ModuleList([KANBlock(
            dim=embed_dims[2],
            drop=drop_rate, drop_path=dpr[1], norm_layer=norm_layer
        )])

        # 解码器的两个KANBlock
        self.dblock1 = nn.ModuleList([KANBlock(
            dim=embed_dims[1],
            drop=drop_rate, drop_path=dpr[0], norm_layer=norm_layer
        )])

        self.dblock2 = nn.ModuleList([KANBlock(
            dim=embed_dims[0],
            drop=drop_rate, drop_path=dpr[1], norm_layer=norm_layer
        )])

        # Tok-KAN中的下采样通过patch_embed来实现
        self.patch_embed3 = PatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0],
                                       embed_dim=embed_dims[1])
        self.patch_embed4 = PatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1],
                                       embed_dim=embed_dims[2])

        self.decoder1 = D_ConvLayer(embed_dims[2], embed_dims[1])  # 这些都是通道数的变化
        self.decoder2 = D_ConvLayer(embed_dims[1], embed_dims[0])
        self.decoder3 = D_ConvLayer(embed_dims[0], embed_dims[0] // 4)
        self.decoder4 = D_ConvLayer(embed_dims[0] // 4, embed_dims[0] // 8)
        self.decoder5 = D_ConvLayer(embed_dims[0] // 8, embed_dims[0] // 8)

    def forward(self, x):
        B = x.shape[0]
        ### Encoder
        ### Conv Stage
        ### Stage 1
        # 外面经过一个最大池化层，下采样两倍
        out = F.relu(F.max_pool2d(self.encoder1(x), 2, 2))
        t1 = out
        # torch.Size([4, 32, 112, 112])
        ### Stage 2
        out = F.relu(F.max_pool2d(self.encoder2(out), 2, 2))
        t2 = out
        # torch.Size([4, 64, 56, 56]) 编码器2
        ### Stage 3
        out = F.relu(F.max_pool2d(self.encoder3(out), 2, 2))
        t3 = out
        # torch.Size([4, 256, 28, 28]) 编码器3之后，未进入tok
        ### Tokenized KAN Stage
        ### Stage 4

        # 进入标记化的KAN块
        # 编码器第一个Tok——KAN
        out, H, W = self.patch_embed3(out)  # torch.Size([4, 196, 320]) embed3中下采样2倍
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out
        # torch.Size([4, 320, 14, 14])
        ### Bottleneck
        # 编码器第二个Tok——KAN
        out, H, W = self.patch_embed4(out)  # embed4中下采样2倍  H x W:7x7
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # torch.Size([4, 512, 7, 7])
        ### Stage 4
        out = F.relu(
            F.interpolate(self.decoder1(out), scale_factor=(2, 2), mode='bilinear'))  # torch.Size([4, 320, 14, 14])
        out = torch.add(out, t4)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)  # torch.Size([4, 196, 320])
        for i, blk in enumerate(self.dblock1):
            out = blk(out, H, W)  # torch.Size([4, 196, 320])
        ### Stage 3
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(
            F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear'))  # torch.Size([4, 256, 28, 28])
        out = torch.add(out, t3)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)

        for i, blk in enumerate(self.dblock2):
            out = blk(out, H, W)  # torch.Size([4, 784, 256])
        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        out = F.relu(F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t2)
        out = F.relu(F.interpolate(self.decoder4(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t1)
        out = F.relu(F.interpolate(self.decoder5(out), scale_factor=(2, 2), mode='bilinear'))

        out = self.cls_seg(out)
        return out


def get_wav(in_channels, pool=True):
    """wavelet decomposition using conv2d"""
    harr_wav_L = 1 / np.sqrt(2) * np.ones((1, 2))
    harr_wav_H = 1 / np.sqrt(2) * np.ones((1, 2))
    harr_wav_H[0, 0] = -1 * harr_wav_H[0, 0]

    harr_wav_LL = np.transpose(harr_wav_L) * harr_wav_L
    harr_wav_LH = np.transpose(harr_wav_L) * harr_wav_H
    harr_wav_HL = np.transpose(harr_wav_H) * harr_wav_L
    harr_wav_HH = np.transpose(harr_wav_H) * harr_wav_H

    filter_LL = torch.from_numpy(harr_wav_LL).unsqueeze(0)
    filter_LH = torch.from_numpy(harr_wav_LH).unsqueeze(0)
    filter_HL = torch.from_numpy(harr_wav_HL).unsqueeze(0)
    filter_HH = torch.from_numpy(harr_wav_HH).unsqueeze(0)

    if pool:
        net = nn.Conv2d
    else:
        net = nn.ConvTranspose2d

    LL = net(in_channels, in_channels,
             kernel_size=2, stride=2, padding=0, bias=False,
             groups=in_channels)
    LH = net(in_channels, in_channels,
             kernel_size=2, stride=2, padding=0, bias=False,
             groups=in_channels)
    HL = net(in_channels, in_channels,
             kernel_size=2, stride=2, padding=0, bias=False,
             groups=in_channels)
    HH = net(in_channels, in_channels,
             kernel_size=2, stride=2, padding=0, bias=False,
             groups=in_channels)

    LL.weight.requires_grad = False
    LH.weight.requires_grad = False
    HL.weight.requires_grad = False
    HH.weight.requires_grad = False

    LL.weight.data = filter_LL.float().unsqueeze(0) \
        .expand(in_channels, -1, -1, -1).clone()
    LH.weight.data = filter_LH.float().unsqueeze(0) \
        .expand(in_channels, -1, -1, -1).clone()
    HL.weight.data = filter_HL.float().unsqueeze(0) \
        .expand(in_channels, -1, -1, -1).clone()
    HH.weight.data = filter_HH.float().unsqueeze(0) \
        .expand(in_channels, -1, -1, -1).clone()

    return LL, LH, HL, HH


class WavePool(nn.Module):
    def __init__(self, in_channels):
        super(WavePool, self).__init__()
        self.LL, self.LH, self.HL, self.HH = get_wav(in_channels)

    def forward(self, x):
        return self.LL(x), self.LH(x), self.HL(x), self.HH(x)


class MSCW(nn.Module):
    """Multi-Scale Channel Weighting module from WPFormer (Ultra-lightweight version)"""

    def __init__(self, d_model=64):
        super(MSCW, self).__init__()
        # Ultra-simplified version: minimal parameters
        hidden_dim = max(d_model // 4, 16)  # Use even smaller hidden dimension
        # Single linear layer for both local and global
        self.attn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Simplified: use global pooling + local features
        pool = torch.mean(x, dim=1, keepdim=True)  # (B, 1, C)
        pool_expanded = pool.expand_as(x)  # (B, N, C)
        combined = x + pool_expanded  # Combine local and global
        attn = self.attn(combined)
        attn = self.sigmoid(attn)
        return attn


class DSConv3x3(nn.Module):
    """Depthwise Separable Convolution 3x3"""

    def __init__(self, in_channel, out_channel, stride=1, dilation=1, relu=True):
        super(DSConv3x3, self).__init__()
        padding = dilation
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=stride, padding=padding,
                      dilation=dilation, groups=in_channel, bias=False),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
            nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )

    def forward(self, x):
        return self.conv(x)


class D2TTransformerBlock(nn.Module):
    """D2TTransformer Block from WPFormer-main (Ultra-lightweight version for memory efficiency).

    This block adapts the MultiheadAttention from WPFormer to work with
    image format input (B, C, H, W) instead of sequence format.
    Heavily optimized for lower memory usage.
    """

    def __init__(self, d_model, num_heads=1, dropout=0.0, proto_size=2):
        super(D2TTransformerBlock, self).__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        # Simplified: use simple pooling instead of WavePool to save memory
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        # Use minimal heads (1) to save memory
        self.self_attn1 = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        # Ultra-simplified MSCW
        self.mscw1 = MSCW(d_model=d_model)

        # Minimal proto_size (2) to save memory
        self.proto_size = proto_size
        # Ultra-simple conv: single depthwise conv
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )
        self.Mheads = nn.Linear(d_model, self.proto_size, bias=False)
        self.mscw2 = MSCW(d_model=d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: Input tensor in image format (B, C, H, W)
        Returns:
            Output tensor in image format (B, C, H, W)
        """
        B, C, H, W = x.size()

        # Aggressive downsampling to save memory: work on 1/2 resolution
        x_down = F.avg_pool2d(x, kernel_size=2, stride=2)  # (B, C, H//2, W//2)
        H_down, W_down = H // 2, W // 2

        # Convert to sequence format
        x_seq = x_down.flatten(2).transpose(1, 2)  # (B, HW/4, C)
        query = x_seq
        b, n1, c = x_seq.size()

        # Simplified frequency branch: use simple pooling instead of wavelet
        feat_pooled = self.pool(x_down)  # (B, C, H//4, W//4)
        feat_pooled_seq = feat_pooled.flatten(2).transpose(1, 2)  # (B, HW/16, C)

        # Downsample query to match pooled features
        query_small = query[:, ::4, :]  # (B, HW/16, C) - downsample to match key
        key_small = value_small = feat_pooled_seq  # (B, HW/16, C)

        # Apply attention on downsampled features
        x1 = self.self_attn1(query=query_small, key=key_small, value=value_small, attn_mask=None)[0]
        x1 = self.norm1(x1 + query_small)

        # Upsample back to H//2 x W//2
        x1_H_small, x1_W_small = H_down // 2, W_down // 2
        x1 = x1.transpose(1, 2).view(b, c, x1_H_small, x1_W_small)
        x1 = F.interpolate(x1, size=(H_down, W_down), mode='bilinear', align_corners=False)
        x1 = x1.flatten(2).transpose(1, 2)  # (B, HW/4, C)

        # Simplified channel attention branch
        feat_conv = self.conv3x3(x_down)  # (B, C, H//2, W//2)
        feat_conv_seq = feat_conv.flatten(2).transpose(1, 2)  # (B, HW/4, C)

        # Use smaller proto size and simpler computation
        multi_heads_weights = self.Mheads(feat_conv_seq)  # (B, HW/4, proto_size)
        multi_heads_weights = F.softmax(multi_heads_weights, dim=1)
        protos = multi_heads_weights.transpose(-1, -2) @ query  # (B, proto_size, C)

        # Simplified: use protos directly
        # protos is (B, proto_size, C), expand to match query
        protos_expanded = protos.unsqueeze(1)  # (B, 1, proto_size, C)
        # Use MSCW on protos (need to reshape for MSCW which expects (B, N, C))
        protos_for_mscw = protos  # (B, proto_size, C)
        attn = self.mscw2(protos_for_mscw)  # (B, proto_size, C)
        # Combine: multi_heads_weights @ attn
        x2 = torch.matmul(multi_heads_weights, attn)  # (B, HW/4, C)
        x2 = self.norm2(x2 + query)

        # Combine two branches
        x_out = x1 + x2  # (B, HW/4, C)

        # Upsample back to original size
        x_out = x_out.transpose(1, 2).view(B, C, H_down, W_down)
        x_out = F.interpolate(x_out, size=(H, W), mode='bilinear', align_corners=False)

        return x_out