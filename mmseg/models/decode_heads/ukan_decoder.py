# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..builder import HEADS
from .decode_head import BaseDecodeHead
from timm.models.layers import DropPath, trunc_normal_
import math

# Import from ukan module
from .ukan import KANBlock, D_ConvLayer


@HEADS.register_module()
class UKANDecoder(BaseDecodeHead):
    """UKAN Decoder Head for semantic segmentation.
    
    This decoder uses UKAN's decoder architecture with KANBlocks
    and D_ConvLayers, designed to work with ResNet50 backbone.
    
    Args:
        in_channels (int): Number of input channels from backbone.
        in_index (int): Index of input feature from backbone.
        embed_dims (list): Embedding dimensions for KAN blocks. Default: [256, 320, 512].
        drop_rate (float): Dropout rate. Default: 0.0.
        drop_path_rate (float): Drop path rate. Default: 0.0.
        tr (bool): Whether to use D2T transformer blocks. Default: False.
        **kwargs: Other arguments for BaseDecodeHead.
    """
    def __init__(self,
                 in_channels=(64, 128, 256, 512),  # ResNet18的4个stage输出通道数
                 in_index=(0, 1, 2, 3),  # 使用所有4个stage
                 embed_dims=[256, 320, 512],
                 drop_rate=0.0,
                 drop_path_rate=0.0,
                 tr=False,
                 norm_layer=nn.LayerNorm,
                 depths=[1, 1],
                 input_transform='multiple_select',  # 接收多个尺度的特征
                 channels=None,  # 如果不指定，将使用decoder5的输出通道数
                 **kwargs):
        # 计算最终输出的通道数
        if channels is None:
            channels = embed_dims[0] // 8  # 32，与decoder5的输出通道数一致
        
        super(UKANDecoder, self).__init__(
            in_channels=in_channels,
            in_index=in_index,
            input_transform=input_transform,
            channels=channels,
            **kwargs)
        
        self.tr = tr
        self.embed_dims = embed_dims
        
        # 适配ResNet18的输出通道数
        # ResNet18: stage0=64, stage1=128, stage2=256, stage3=512
        # 我们需要将ResNet18的特征映射到UKAN的embed_dims空间
        
        # 获取最后一个stage的通道数（bottleneck）
        if isinstance(in_channels, (list, tuple)):
            bottleneck_channels = in_channels[-1]  # 512
            stage2_channels = in_channels[2]  # 256
            stage1_channels = in_channels[1]  # 128
            stage0_channels = in_channels[0]  # 64
        else:
            bottleneck_channels = in_channels
            stage2_channels = in_channels
            stage1_channels = in_channels
            stage0_channels = in_channels
        
        # 将ResNet18的512通道映射到embed_dims[2] (512)
        self.bottleneck_conv = nn.Sequential(
            nn.Conv2d(bottleneck_channels, embed_dims[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dims[2]),
            nn.ReLU(inplace=True)
        )
        
        # 将ResNet18的256通道映射到embed_dims[1] (320) - 用于skip connection
        self.skip_conv1 = nn.Sequential(
            nn.Conv2d(stage2_channels, embed_dims[1], kernel_size=1),
            nn.BatchNorm2d(embed_dims[1]),
            nn.ReLU(inplace=True)
        )
        
        # 将ResNet18的128通道映射到embed_dims[0] (256) - 用于skip connection
        self.skip_conv2 = nn.Sequential(
            nn.Conv2d(stage1_channels, embed_dims[0], kernel_size=1),
            nn.BatchNorm2d(embed_dims[0]),
            nn.ReLU(inplace=True)
        )
        
        # 将ResNet18的64通道映射到embed_dims[0]//4 (64) - 用于skip connection
        self.skip_conv3 = nn.Sequential(
            nn.Conv2d(stage0_channels, embed_dims[0] // 4, kernel_size=1),
            nn.BatchNorm2d(embed_dims[0] // 4),
            nn.ReLU(inplace=True)
        )
        
        # 解码器的norm层
        self.dnorm3 = norm_layer(embed_dims[1])  # 320
        self.dnorm4 = norm_layer(embed_dims[0])  # 256
        
        # Drop path rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        # 解码器的KANBlocks
        self.dblock1 = nn.ModuleList([KANBlock(
            dim=embed_dims[1],
            drop=drop_rate,
            drop_path=dpr[0],
            norm_layer=norm_layer
        )])
        
        self.dblock2 = nn.ModuleList([KANBlock(
            dim=embed_dims[0],
            drop=drop_rate,
            drop_path=dpr[1],
            norm_layer=norm_layer
        )])

        
        # 解码器卷积层
        self.decoder1 = D_ConvLayer(embed_dims[2], embed_dims[1])  # 512 -> 320
        self.decoder2 = D_ConvLayer(embed_dims[1], embed_dims[0])  # 320 -> 256
        self.decoder3 = D_ConvLayer(embed_dims[0], embed_dims[0] // 4)  # 256 -> 64
        self.decoder4 = D_ConvLayer(embed_dims[0] // 4, embed_dims[0] // 8)  # 64 -> 32
        self.decoder5 = D_ConvLayer(embed_dims[0] // 8, embed_dims[0] // 8)  # 32 -> 32
        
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
    
    def forward(self, inputs):
        """
        Args:
            inputs: List of multi-level features from ResNet18 backbone
                After _transform_inputs with multiple_select:
                - inputs[0]: stage 0 output [B, 64, H/4, W/4]
                - inputs[1]: stage 1 output [B, 128, H/8, W/8]
                - inputs[2]: stage 2 output [B, 256, H/16, W/16]
                - inputs[3]: stage 3 output [B, 512, H/32, W/32]
        
        Returns:
            output: Segmentation logits [B, num_classes, H, W]
        """
        # Transform inputs (handles multiple_select)
        inputs = self._transform_inputs(inputs)
        
        B = inputs[0].shape[0]
        
        # 获取不同尺度的特征
        # ResNet18输出: stage0(64), stage1(128), stage2(256), stage3(512)
        t1 = self.skip_conv3(inputs[0])  # [B, 64, H/4, W/4]
        t2 = self.skip_conv2(inputs[1])  # [B, 256, H/8, W/8]
        t3 = self.skip_conv1(inputs[2])  # [B, 320, H/16, W/16]
        
        # Bottleneck: 最深层特征
        out = self.bottleneck_conv(inputs[3])  # [B, 512, H/32, W/32]
        
        if self.tr:
            t3 = self.tr_model1(t3) + t3
            out = self.tr_model2(out) + out
        
        # Decoder Stage 1: 512 -> 320, 与t3融合
        # 获取t3的尺寸以确保匹配
        _, _, t3_h, t3_w = t3.shape
        out = self.decoder1(out)
        out = F.relu(F.interpolate(out, size=(t3_h, t3_w), mode='bilinear', align_corners=False))
        out = torch.add(out, t3)  # [B, 320, H/16, W/16]
        
        # KANBlock处理
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)  # [B, H*W, 320]
        for i, blk in enumerate(self.dblock1):
            out = blk(out, H, W)
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, 320, H, W]
        
        # Decoder Stage 2: 320 -> 256, 与t2融合
        # 获取t2的尺寸以确保匹配
        _, _, t2_h, t2_w = t2.shape
        out = self.decoder2(out)
        out = F.relu(F.interpolate(out, size=(t2_h, t2_w), mode='bilinear', align_corners=False))
        out = torch.add(out, t2)  # [B, 256, H/8, W/8]
        
        # KANBlock处理
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)  # [B, H*W, 256]
        for i, blk in enumerate(self.dblock2):
            out = blk(out, H, W)
        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, 256, H, W]
        
        # Decoder Stage 3: 256 -> 64, 与t1融合
        # 获取t1的尺寸以确保匹配
        _, _, t1_h, t1_w = t1.shape
        out = self.decoder3(out)
        out = F.relu(F.interpolate(out, size=(t1_h, t1_w), mode='bilinear', align_corners=False))
        out = torch.add(out, t1)  # [B, 64, H/4, W/4]
        
        # Decoder Stage 4: 64 -> 32 (上采样2倍)
        _, _, h, w = out.shape
        out = self.decoder4(out)
        out = F.relu(F.interpolate(out, size=(h * 2, w * 2), mode='bilinear', align_corners=False))
        
        # Decoder Stage 5: 32 -> 32 (上采样2倍，最终输出)
        _, _, h, w = out.shape
        out = self.decoder5(out)
        out = F.relu(F.interpolate(out, size=(h * 2, w * 2), mode='bilinear', align_corners=False))
        
        # Final classification
        out = self.cls_seg(out)
        
        return out
