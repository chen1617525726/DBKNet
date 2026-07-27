# Copyright (c) OpenMMLab. All rights reserved.
import torch.nn as nn
import torch.nn.functional as F
import torch
from segmentation_models_pytorch.base import SegmentationHead
from ..builder import HEADS
from .decode_head import BaseDecodeHead
from .unet_orig import (
    UnetBackbone, UnetHead, Up, DoubleConv, CoordAtt, ASPP
)


class CrossDirectionalAttention(nn.Module):
    """Cross-Directional Attention (CDA) module for exploring correlations 
    between predisaster and postdisaster features.
    
    Based on BDANet paper: explores channel-wise and spatial-wise correlations
    between two branches in a cross manner.
    """
    def __init__(self, channels):
        super(CrossDirectionalAttention, self).__init__()
        self.channels = channels
        
        # Channel attention: global average pooling + dimension reduction
        self.channel_reduce = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Spatial attention: 1x1 conv
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels * 2, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, pre_feat, post_feat):
        """
        Args:
            pre_feat: predisaster features [B, C, H, W]
            post_feat: postdisaster features [B, C, H, W]
        
        Returns:
            pre_out: enhanced predisaster features
            post_out: enhanced postdisaster features
        """
        # Channel attention: cross-directional
        cat_feat = torch.cat([pre_feat, post_feat], dim=1)  # [B, 2C, H, W]
        channel_att = self.channel_reduce(cat_feat)  # [B, C, 1, 1]
        
        # Cross multiplication: use post's attention on pre, and vice versa
        pre_cha = channel_att * post_feat + pre_feat
        post_cha = channel_att * pre_feat + post_feat
        
        # Spatial attention: cross-directional
        cat_cha = torch.cat([pre_cha, post_cha], dim=1)  # [B, 2C, H, W]
        spatial_att = self.spatial_conv(cat_cha)  # [B, 1, H, W]
        
        # Cross multiplication: use post's attention on pre, and vice versa
        pre_out = spatial_att * post_cha + pre_cha
        post_out = spatial_att * pre_cha + post_cha
        
        return pre_out, post_out


class DualBranchUnetHead(nn.Module):
    """Dual branch U-Net decoder head with CDA modules."""
    def __init__(self, num_classes, decoder_channel=[64, 32, 16, 16, 8], use_cda=True):
        super(DualBranchUnetHead, self).__init__()
        self.use_cda = use_cda
        
        # Up-sampling layers for both branches
        self.pre_up1 = Up(decoder_channel[0], decoder_channel[1])
        self.pre_up2 = Up(decoder_channel[1] * 2, decoder_channel[2])
        self.pre_up3 = Up(decoder_channel[2] * 2, decoder_channel[3])
        self.pre_up4 = Up(decoder_channel[3] * 2, decoder_channel[4])
        
        self.post_up1 = Up(decoder_channel[0], decoder_channel[1])
        self.post_up2 = Up(decoder_channel[1] * 2, decoder_channel[2])
        self.post_up3 = Up(decoder_channel[2] * 2, decoder_channel[3])
        self.post_up4 = Up(decoder_channel[3] * 2, decoder_channel[4])
        
        # CDA modules at different decoder levels
        # Note: CDA is applied after upsampling, so channels are doubled due to concatenation
        if use_cda:
            self.cda1 = CrossDirectionalAttention(decoder_channel[1] * 2)  # After up1, channels are doubled
            self.cda2 = CrossDirectionalAttention(decoder_channel[2] * 2)  # After up2, channels are doubled
            self.cda3 = CrossDirectionalAttention(decoder_channel[3] * 2)  # After up3, channels are doubled
        
        # Feature fusion: concatenate features from both branches
        # After up4, each branch has decoder_channel[4] * 2 channels (due to skip connection)
        # So concatenated features have decoder_channel[4] * 2 * 2 channels
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(decoder_channel[4] * 2 * 2, decoder_channel[4] * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channel[4] * 2),
            nn.ReLU(inplace=True)
        )
        
        self.head = SegmentationHead(decoder_channel[4] * 2, num_classes, kernel_size=1)
    
    def forward(self, pre_inputs, post_inputs):
        """
        Args:
            pre_inputs: list of predisaster features [x1, x2, x3, x4, x5]
            post_inputs: list of postdisaster features [x1, x2, x3, x4, x5]
        
        Returns:
            output: segmentation logits
        """
        # Decoder level 1
        pre_out = self.pre_up1(pre_inputs[4], pre_inputs[3])
        post_out = self.post_up1(post_inputs[4], post_inputs[3])
        
        if self.use_cda:
            pre_out, post_out = self.cda1(pre_out, post_out)
        
        # Decoder level 2
        pre_out = self.pre_up2(pre_out, pre_inputs[2])
        post_out = self.post_up2(post_out, post_inputs[2])
        
        if self.use_cda:
            pre_out, post_out = self.cda2(pre_out, post_out)
        
        # Decoder level 3
        pre_out = self.pre_up3(pre_out, pre_inputs[1])
        post_out = self.post_up3(post_out, post_inputs[1])
        
        if self.use_cda:
            pre_out, post_out = self.cda3(pre_out, post_out)
        
        # Decoder level 4
        pre_out = self.pre_up4(pre_out, pre_inputs[0])
        post_out = self.post_up4(post_out, post_inputs[0])
        
        # Concatenate features from both branches
        fused = torch.cat([pre_out, post_out], dim=1)  # [B, C*2*2, H, W]
        
        # Dimension reduction
        fused = self.fusion_conv(fused)  # [B, C*2, H, W]
        
        # Final classification
        output = self.head(fused)
        
        return output


@HEADS.register_module()
class UnetDualBranch(BaseDecodeHead):
    """Dual branch U-Net for building damage assessment.
    
    This architecture processes predisaster and postdisaster images separately
    in two branches, then fuses features in the decoder using CDA modules.
    
    Based on BDANet paper architecture.
    """
    def __init__(self, 
                 in_channels=6,  # 6 channels: 3 for pre + 3 for post
                 coord_att=False,
                 tr=False,
                 use_cda=True,  # Whether to use Cross-Directional Attention
                 out_channels=64,
                 **kwargs):
        super(UnetDualBranch, self).__init__(**kwargs)
        
        # Split input channels: first 3 for predisaster, last 3 for postdisaster
        assert in_channels == 6, "Input should be 6 channels (3 pre + 3 post)"
        
        # Two separate backbones for predisaster and postdisaster
        self.pre_backbone = UnetBackbone(
            in_channels=3, 
            channel_list=[8, 16, 16, 32, 64],
            coord_att=coord_att,
            tr=tr
        )
        
        self.post_backbone = UnetBackbone(
            in_channels=3,
            channel_list=[8, 16, 16, 32, 64],
            coord_att=coord_att,
            tr=tr
        )
        
        # Dual branch decoder head with CDA
        self.head = DualBranchUnetHead(
            num_classes=out_channels,
            decoder_channel=[64, 32, 16, 16, 8],
            use_cda=use_cda
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor [B, 6, H, W]
                - Channels 0-2: predisaster image
                - Channels 3-5: postdisaster image
        
        Returns:
            output: Segmentation logits [B, num_classes, H, W]
        """
        # Split input into predisaster and postdisaster
        pre_img = x[:, :3, :, :]  # [B, 3, H, W]
        post_img = x[:, 3:, :, :]  # [B, 3, H, W]
        
        # Extract features from both branches
        pre_features = self.pre_backbone(pre_img)  # [x1, x2, x3, x4, x5]
        post_features = self.post_backbone(post_img)  # [x1, x2, x3, x4, x5]
        
        # Decode and fuse features
        out = self.head(pre_features, post_features)
        
        # Final classification layer
        out = self.cls_seg(out)
        
        return out
