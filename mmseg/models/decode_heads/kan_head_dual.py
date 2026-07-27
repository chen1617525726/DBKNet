# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.ops import resize
from ..builder import HEADS
from .decode_head import BaseDecodeHead
from .kan_head import KANModule
from .ukan import ConvSwinMerge, D2TTransformerBlock




@HEADS.register_module()
class KanHeadDual(BaseDecodeHead):
    """KAN-based Head for Dual Encoder (ResNet18 + BiFormerTiny).

    This head receives concatenated features from two encoders and uses
    1x1 convolutions to adjust channel dimensions before passing to decoder.

    Args:
        scales (tuple[int]): Scales for multi-scale feature extraction.
            Default: (1, 6, 12, 18).
        c1_in_channels (int): The input channels of c1 decoder. If is 0,
            the no decoder will be used.
        c1_channels (int): The intermediate channels of c1 decoder.
        resnet_channels (tuple): ResNet18 output channels for each stage.
        biformer_channels (tuple): BiFormerTiny output channels for each stage.
        target_channels (tuple): Target channels after 1x1 conv for each stage.
    """

    def __init__(self, 
                 scales=(1, 6, 12), 
                 c1_in_channels=0, 
                 c1_channels=48,
                 resnet_channels=(64, 128, 256, 512),
                 biformer_channels=None,  # Will be inferred from BiFormerTiny, default: (64, 128, 256, 512)
                 target_channels=(64, 128, 256, 512),  # Target channels after fusion
                 drop=0.0, 
                 norm_layer=nn.LayerNorm,
                 merge=False,  # If True, use ConvSwinMerge to replace 1x1 convs
                 tr=False,  # If True, use D2TTransformerBlock after c1_output
                 **kwargs):
        # Extract in_channels from kwargs before calling super()
        in_channels = kwargs.get('in_channels', None)
        
        # If in_channels is provided as tuple/list, use it directly
        # Otherwise, calculate from resnet_channels and biformer_channels
        if isinstance(in_channels, (list, tuple)) and len(in_channels) == 4:
            input_channels_list = list(in_channels)
        elif biformer_channels:
            input_channels_list = [resnet_channels[i] + biformer_channels[i] for i in range(4)]
        else:
            # Default: BiFormerTiny has same channels as ResNet18: (64, 128, 256, 512)
            # Concatenated: (128, 256, 512, 1024)
            input_channels_list = [resnet_channels[i] * 2 for i in range(4)]
        
        # Update kwargs with correct in_channels
        kwargs['in_channels'] = tuple(input_channels_list)
        
        super(KanHeadDual, self).__init__(**kwargs)
        assert isinstance(scales, (list, tuple))
        self.scales = scales
        self.c1_in_channels = c1_in_channels
        self.c1_channels = c1_channels
        self.drop = drop
        self.norm_layer = norm_layer
        self.merge = merge
        self.tr = tr
        
        # Channel adjustment layers for each stage
        # Input: concatenated ResNet + MaxViT features
        # Output: target_channels
        self.channel_adjusts = nn.ModuleList()
        
        for i in range(4):
            if merge:
                # Use ConvSwinMerge to replace 1x1 conv
                adjust = ConvSwinMerge(
                    input_channels_list[i],
                    target_channels[i])
            else:
                # Original 1x1 conv
                adjust = ConvModule(
                    input_channels_list[i],
                    target_channels[i],
                    1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg)
            self.channel_adjusts.append(adjust)
        
        # Store for reference
        self.resnet_channels = resnet_channels
        self.biformer_channels = biformer_channels
        self.target_channels = target_channels
        
        # Image pooling branch (uses last stage features)
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvModule(
                target_channels[3],
                self.channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        
        # KAN-based multi-scale module (uses last stage features)
        self.kan_modules = KANModule(
            scales=scales,
            in_channels=target_channels[3],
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
        
        # C1 decoder branch (optional)
        if c1_in_channels > 0:
            self.c1_bottleneck = ConvModule(
                target_channels[0],  # Use adjusted channel from stage 0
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

    def forward(self, inputs):
        """Forward function.
        
        Args:
            inputs: List of multi-level features from dual encoders
                Each element is concatenated [ResNet_feat, BiFormerTiny_feat]
                - inputs[0]: stage 0 [B, resnet_ch0+biformer_ch0, H/4, W/4] = [B, 128, H/4, W/4]
                - inputs[1]: stage 1 [B, resnet_ch1+biformer_ch1, H/8, W/8] = [B, 256, H/8, W/8]
                - inputs[2]: stage 2 [B, resnet_ch2+biformer_ch2, H/16, W/16] = [B, 512, H/16, W/16]
                - inputs[3]: stage 3 [B, resnet_ch3+biformer_ch3, H/32, W/32] = [B, 1024, H/32, W/32]
        """
        # Transform inputs (handles multiple_select)
        inputs = self._transform_inputs(inputs)
        
        # Adjust channels for each stage using 1x1 conv
        adjusted_inputs = []
        for i, inp in enumerate(inputs):
            adjusted = self.channel_adjusts[i](inp)
            adjusted_inputs.append(adjusted)
        
        # Use last stage features for main decoder
        x = adjusted_inputs[3]
        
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
        
        # Apply shared KAN layer enhancement (from KANModule)
        B, C, H, W = output.shape
        output_kan = output.flatten(2).transpose(1, 2)  # [B, H*W, C]
        output_kan = self.kan_modules.shared_kan_layer(output_kan, H, W)
        output_kan = self.kan_modules.shared_dwconv(output_kan, H, W)
        output_kan = output_kan.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]

        # Residual connection
        output = output + output_kan
        
        # C1 decoder branch (if enabled)
        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(adjusted_inputs[0])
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
