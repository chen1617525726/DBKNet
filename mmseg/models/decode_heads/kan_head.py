# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.ops import resize
from ..builder import HEADS
from .decode_head import BaseDecodeHead
from .ukan import KANLayer, DW_bn_relu, ConvSwinMerge, D2TTransformerBlock


class KANModule(nn.Module):
    """KAN-based Multi-scale Module, replacing ASPP with KAN convolutions.

    Args:
        scales (tuple[int]): Different scales for multi-scale feature extraction.
        in_channels (int): Input channels.
        channels (int): Channels after modules, before conv_seg.
        norm_layer: Normalization layer type.
        drop (float): Dropout rate.
    """

    def __init__(self, scales, in_channels, channels, norm_layer=nn.LayerNorm, drop=0.0):
        super(KANModule, self).__init__()
        self.scales = scales
        self.in_channels = in_channels
        self.channels = channels
        self.norm_layer = norm_layer
        self.drop = drop
        
        # 为每个scale创建独立的模块（只使用传统卷积，KAN层在bottleneck后共享使用）
        self.scale_modules = nn.ModuleList()
        
        for scale in scales:
            # 多尺度卷积（不使用KAN，减少显存占用）
            conv = nn.Sequential(
                nn.Conv2d(in_channels, channels, kernel_size=1 if scale == 1 else 3, 
                         padding=0 if scale == 1 else scale, dilation=scale),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
            self.scale_modules.append(conv)
        
        # 共享的KAN层（在bottleneck后使用，而不是每个scale都用）
        # 这样可以大幅减少显存占用
        self.shared_kan_layer = KANLayer(
            in_features=channels,
            hidden_features=channels,
            out_features=channels,
            act_layer=nn.GELU,
            drop=drop
        )
        
        # 共享的深度卷积
        self.shared_dwconv = DW_bn_relu(channels)

    def forward(self, x):
        """Forward function."""
        B, C, H, W = x.shape
        
        # 应用多尺度卷积（不使用KAN，减少显存占用）
        scale_outs = []
        for scale_module in self.scale_modules:
            scale_out = scale_module(x)
            # 如果尺寸不匹配，上采样到原始尺寸
            if scale_out.shape[2:] != (H, W):
                scale_out = F.interpolate(scale_out, size=(H, W), mode='bilinear', align_corners=False)
            scale_outs.append(scale_out)
        
        return scale_outs


@HEADS.register_module()
class KanHead(BaseDecodeHead):
    """KAN-based Head for Semantic Image Segmentation.

    This head replaces ASPP with KAN convolutions for multi-scale feature extraction.

    Args:
        scales (tuple[int]): Scales for multi-scale feature extraction.
            Default: (1, 6, 12, 18).
        c1_in_channels (int): The input channels of c1 decoder. If is 0,
            the no decoder will be used.
        c1_channels (int): The intermediate channels of c1 decoder.
    """

    def __init__(self, scales=(1, 6, 12, 18), c1_in_channels=0, c1_channels=48, 
                 drop=0.0, norm_layer=nn.LayerNorm, merge=False, 
                 resnet_channels=(64, 128, 256, 512), tr=False, **kwargs):
        # If merge=True, we need to receive all 4 stages
        if merge:
            # Override input_transform and in_index to receive all stages
            kwargs['input_transform'] = 'multiple_select'
            kwargs['in_index'] = (0, 1, 2, 3)
            # Override in_channels to be a tuple of 4 channels
            if 'in_channels' not in kwargs or isinstance(kwargs['in_channels'], int):
                kwargs['in_channels'] = resnet_channels
        
        super(KanHead, self).__init__(**kwargs)
        assert isinstance(scales, (list, tuple))
        self.scales = scales
        self.c1_in_channels = c1_in_channels
        self.c1_channels = c1_channels
        self.drop = drop
        self.norm_layer = norm_layer
        self.merge = merge
        self.resnet_channels = resnet_channels
        self.tr = tr
        
        # If merge=True, add ConvSwinMerge modules after ResNet18 outputs
        if merge:
            self.merge_modules = nn.ModuleList()
            for i in range(4):
                merge_module = ConvSwinMerge(
                    resnet_channels[i],
                    resnet_channels[i])
                self.merge_modules.append(merge_module)
            # When merge=True, in_channels is a tuple, use the last stage's channels
            main_in_channels = resnet_channels[3]
        else:
            # Original behavior: in_channels is an int
            main_in_channels = self.in_channels if isinstance(self.in_channels, int) else self.in_channels[-1]
        
        # Image pooling branch
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvModule(
                main_in_channels,
                self.channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        
        # KAN-based multi-scale module
        self.kan_modules = KANModule(
            scales=scales,
            in_channels=main_in_channels,
            channels=self.channels,
            norm_layer=norm_layer,
            drop=drop
        )
        
        # Bottleneck to fuse multi-scale features
        self.bottleneck = ConvModule(
            (len(scales) + 1) * self.channels,  # +1 for image pool
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        
        # 在KANModule中已经定义了shared_kan_layer和shared_dwconv
        # 这里需要在forward中使用它们
        
        # C1 decoder branch (optional)
        if c1_in_channels > 0:
            # When merge=True, use the first stage's channels after ConvSwinMerge
            c1_input_channels = resnet_channels[0] if merge else c1_in_channels
            self.c1_bottleneck = ConvModule(
                c1_input_channels,
                c1_channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)
        else:
            self.c1_bottleneck = None
        
        # Final fusion
        if c1_in_channels > 0:
            self.sep_bottleneck = nn.Sequential(
                ConvModule(
                    self.channels + c1_channels,
                    self.channels,
                    3,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg),
                ConvModule(
                    self.channels,
                    self.channels,
                    3,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
            # D2TTransformerBlock after c1_output if tr=True
            if tr:
                self.tr_block = D2TTransformerBlock(d_model=self.channels, num_heads=1, dropout=drop)
            else:
                self.tr_block = None
        else:
            self.sep_bottleneck = None
            self.tr_block = None

    def _forward_feature(self, inputs):
        """Forward function for feature maps before classifying each pixel with
        ``self.cls_seg`` fc.

        Args:
            inputs (list[Tensor]): List of multi-level img features.

        Returns:
            feats (Tensor): A tensor of shape (batch_size, self.channels,
                H, W) which is feature map for last layer of decoder head.
        """
        x = self._transform_inputs(inputs)
        
        # Image pooling branch
        img_pool = resize(
            self.image_pool(x),
            size=x.size()[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        
        # KAN-based multi-scale branches
        kan_outs = self.kan_modules(x)
        
        # Concatenate all features
        all_outs = [img_pool] + kan_outs
        all_outs = torch.cat(all_outs, dim=1)
        
        # Bottleneck fusion
        feats = self.bottleneck(all_outs)
        
        # 应用共享的KAN层增强特征（在bottleneck后，减少显存占用）
        B, C, H, W = feats.shape
        feats_kan = feats.flatten(2).transpose(1, 2)  # [B, H*W, C]
        feats_kan = self.kan_modules.shared_kan_layer(feats_kan, H, W)
        feats_kan = self.kan_modules.shared_dwconv(feats_kan, H, W)
        feats_kan = feats_kan.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        
        # 残差连接
        feats = feats + feats_kan
        
        return feats

    def forward(self, inputs):
        """Forward function."""
        # If merge=True, process all 4 stages with ConvSwinMerge
        if self.merge:
            # inputs is a list of 4 feature maps from ResNet18 stages
            merged_inputs = []
            for i, inp in enumerate(inputs):
                merged = self.merge_modules[i](inp)
                merged_inputs.append(merged)
            # Use the last stage (index 3) for main decoder
            x = merged_inputs[3]
            # Store merged inputs for c1 decoder if needed
            c1_input = merged_inputs[0] if self.c1_bottleneck is not None else None
        else:
            # Original behavior: single input
            x = self._transform_inputs(inputs)
            c1_input = inputs[0] if isinstance(inputs, (list, tuple)) and self.c1_bottleneck is not None else None
        
        # Image pooling branch
        img_pool = resize(
            self.image_pool(x),
            size=x.size()[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        
        # KAN-based multi-scale branches
        kan_outs = self.kan_modules(x)
        
        # Concatenate all features
        all_outs = [img_pool] + kan_outs
        all_outs = torch.cat(all_outs, dim=1)
        
        # Bottleneck fusion
        output = self.bottleneck(all_outs)
        
        # 应用共享的KAN层增强特征（在bottleneck后，减少显存占用）
        B, C, H, W = output.shape
        output_kan = output.flatten(2).transpose(1, 2)  # [B, H*W, C]
        output_kan = self.kan_modules.shared_kan_layer(output_kan, H, W)
        output_kan = self.kan_modules.shared_dwconv(output_kan, H, W)
        output_kan = output_kan.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        
        # 残差连接
        output = output + output_kan
        
        # C1 decoder branch (if enabled)
        if self.c1_bottleneck is not None:
            if c1_input is not None:
                c1_output = self.c1_bottleneck(c1_input)
            else:
                # Fallback to original behavior
                c1_output = self.c1_bottleneck(inputs[0] if isinstance(inputs, (list, tuple)) else inputs)
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners)
            output = torch.cat([output, c1_output], dim=1)
            output = self.sep_bottleneck(output)
            # Apply D2TTransformerBlock if tr=True
            if self.tr_block is not None:
                output = self.tr_block(output) + output
        
        # Final classification
        output = self.cls_seg(output)
        return output
