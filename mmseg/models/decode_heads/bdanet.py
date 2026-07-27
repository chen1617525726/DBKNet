"""BDANet decode head (registered in mmseg `HEADS`).

This repository includes `EncoderDecoderFull` which directly feeds the raw
image tensor into the `decode_head`. This head is implemented accordingly:
it is a full-image encoder-decoder network (no external backbone needed).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import HEADS
from .decode_head import BaseDecodeHead


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, act: bool = True):
        super().__init__()
        padding = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.f = nn.Sequential(
            _ConvBNAct(ch, ch, 3, True),
            _ConvBNAct(ch, ch, 3, False),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.f(x))


class _Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pre = _ConvBNAct(in_ch, out_ch, 3, True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block = _ResBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        x = self.pool(x)
        return self.block(x)


class _Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.proj = _ConvBNAct(in_ch + skip_ch, out_ch, 1, True)
        self.block = _ResBlock(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        return self.block(x)


@HEADS.register_module()
class BDANet(BaseDecodeHead):
    """A lightweight BDANet-style head for change-detection style 6-channel input.

    It supports `EncoderDecoderFull` (input is image tensor) and reuses
    `BaseDecodeHead`'s loss/metric code paths.
    """

    def __init__(
        self,
        in_channels_img: int = 6,
        base_channels: int = 48,
        num_classes: int = 5,
        align_corners: bool = False,
        **kwargs,
    ):
        # BaseDecodeHead's input transform is not used (we don't consume a
        # backbone feature list), but keeping BaseDecodeHead gives us losses.
        super().__init__(
            num_classes=num_classes,
            channels=base_channels,
            align_corners=align_corners,
            **kwargs,
        )

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            _ConvBNAct(in_channels_img, c1, 3, True),
            _ResBlock(c1),
        )
        self.down1 = _Down(c1, c2)
        self.down2 = _Down(c2, c3)
        self.down3 = _Down(c3, c4)

        self.bottleneck = nn.Sequential(
            _ConvBNAct(c4, c4, 3, True),
            _ResBlock(c4),
        )

        self.up3 = _Up(c4, c4, c3)
        self.up2 = _Up(c3, c3, c2)
        self.up1 = _Up(c2, c2, c1)

        # Ensure classifier conv matches our final feature channels.
        self.conv_seg = nn.Conv2d(c1, self.out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)     # c1, H, W
        s2 = self.down1(s1)   # c2, H/2, W/2
        s3 = self.down2(s2)   # c3, H/4, W/4
        s4 = self.down3(s3)   # c4, H/8, W/8

        b = self.bottleneck(s4)

        d3 = self.up3(b, s4)   # c3, H/8, W/8
        d2 = self.up2(d3, s3)  # c2, H/4, W/4
        d1 = self.up1(d2, s2)  # c1, H/2, W/2
        d1 = F.interpolate(d1, size=s1.shape[2:], mode='bilinear', align_corners=False)

        return self.cls_seg(d1)

