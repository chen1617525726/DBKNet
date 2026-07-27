norm_cfg = dict(type='SyncBN', requires_grad=True)
backbone_norm_cfg = dict(type='LN', requires_grad=True)
model = dict(
    type='DualEncoderDecoder',
    da=True,  # Enable dual encoder mode
    pretrained='open-mmlab://resnet18_v1c',
    backbone=dict(
        type='ResNetV1c',
        in_channels=6,
        depth=18,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    decode_head=dict(
        type='KanHeadDual',
        in_channels=(128, 256, 512, 1024),  # Concatenated ResNet+MaxViT channels (will be adjusted dynamically)
        in_index=(0, 1, 2, 3),  # Use all 4 stages
        input_transform='multiple_select',  # Receive multiple scale features
        channels=256,  # KAN模块的输出通道数（减少显存占用）
        scales=(1, 6, 12),  # 多尺度膨胀率（减少scale数量以节省显存）
        resnet_channels=(64, 128, 256, 512),  # ResNet18的4个stage输出通道数
        target_channels=(64, 128, 256, 512),  # 经过1x1卷积后的目标通道数
        c1_in_channels=64,  # ResNet18第一个stage的输出通道数，用于skip connection
        c1_channels=48,  # C1解码器的中间通道数
        drop=0.1,  # Dropout率
        merge=True,  # 使用ConvSwinMerge模块替换1x1卷积
        tr=True,
        num_classes=3,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True),
            dict(type='LovaszLoss', loss_type='multi_class', loss_name='loss_lovasz',
                 loss_weight=1.0, per_image=True),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=1.0)
        ],
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'TifDataset'
img_size = (256, 256)
img_norm_cfg = dict(
    mean=[0, 0, 0, 0, 0, 0],
    std=[1, 1, 1, 1, 1, 1],
    to_rgb=False)
train_pipeline = [
    dict(type='LoadImageFromFileTif'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', img_scale=img_size, keep_ratio=False),
    # ---- 数据增强：水平+垂直翻转 ----
    dict(type='RandomFlip', flip_ratio=0.5, direction='horizontal'),
    dict(type='RandomFlip', flip_ratio=0.5, direction='vertical'),
    # ---- 数据增强：随机旋转 ----
    dict(type='RandomRotate', prob=0.5, degree=90, pad_val=0, seg_pad_val=255),
    dict(type='RemoteSensingNormalize', **img_norm_cfg),
    dict(type='Pad', size=img_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFileTif'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=img_size,
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=False),
            dict(type='RemoteSensingNormalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data_root = "./datasets/"
data = dict(
    samples_per_gpu=12,
    workers_per_gpu=6,
    train=dict(
        type='RepeatDataset',
        times=1,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            img_dir='train/images',
            ann_dir='train/labels',
            pipeline=train_pipeline),
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='test/images',
        ann_dir='test/labels',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='test/images',
        ann_dir='test/labels',
        pipeline=test_pipeline))
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TensorboardLoggerHook'),
        dict(type='TextLoggerHook', by_epoch=False)
    ])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = False
find_unused_parameters = True
# ---- 优化器：AdamW + 合理的weight_decay ----
optimizer = dict(type='AdamW', lr=5e-4, betas=(0.9, 0.999), weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=1.0, norm_type=2))
# ---- 学习率策略：增加warmup ----
lr_config = dict(
    policy='poly', power=0.9, min_lr=1e-6, by_epoch=False,
    warmup='linear', warmup_iters=1500, warmup_ratio=1e-3)
runner = dict(
    type='IterBasedRunner',
    max_iters=10000)
checkpoint_config = dict(
    by_epoch=False,
    save_optimizer=False,
    interval=10000)
evaluation = dict(
    interval=2000,
    metric=['mIoU', 'mFscore', 'mDice'])
work_dir = f'./work_dirs/{{ fileBasenameNoExtension }}'