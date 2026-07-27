_base_ = '../my_config_datasat8/base_all.py'

model = dict(
    decode_head=dict(
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                reduction='none'
            ),
            dict(
                type='LovaszLoss',
                loss_weight=1.0,
                reduction='none'
            )
        ]
    )
)

work_dir = './work_dirs/datasat8_loss/base_all_ce_lovasz'
