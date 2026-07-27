from pathlib import Path

src_path = Path('my_config/base_all.py')
src = src_path.read_text(encoding='utf-8')

def replace_loss_block(text, new_block):
    key = '        loss_decode='
    start = text.index(key)
    bracket_start = text.index('[', start)

    depth = 0
    end = None
    for i in range(bracket_start, len(text)):
        if text[i] == '[':
            depth += 1
        elif text[i] == ']':
            depth -= 1
            if depth == 0:
                end = i + 1
                if end < len(text) and text[end] == ',':
                    end += 1
                break

    if end is None:
        raise RuntimeError('没有找到 loss_decode 的结束位置')

    return text[:start] + new_block + text[end:]


loss_blocks = {
    'loss_ce': """        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True)
        ],""",

    'loss_ce_dice': """        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=1.0)
        ],""",

    'loss_ce_lovasz': """        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True),
            dict(type='LovaszLoss', loss_type='multi_class', loss_name='loss_lovasz',
                 loss_weight=1.0, per_image=True)
        ],""",

    'loss_ce_lovasz_dice_equal': """        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True),
            dict(type='LovaszLoss', loss_type='multi_class', loss_name='loss_lovasz',
                 loss_weight=1.0, per_image=True),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=1.0)
        ],""",

    'loss_ce_2lovasz_dice': """        loss_decode=[
            dict(type='CrossEntropyLoss', loss_name='loss_ce', use_sigmoid=False,
                 loss_weight=1.0, avg_non_ignore=True),
            dict(type='LovaszLoss', loss_type='multi_class', loss_name='loss_lovasz',
                 loss_weight=2.0, per_image=True),
            dict(type='DiceLoss', loss_name='loss_dice', loss_weight=1.0)
        ],""",
}

out_dir = Path('my_config')
for name, block in loss_blocks.items():
    out_text = replace_loss_block(src, block)
    out_path = out_dir / f'{name}.py'
    out_path.write_text(out_text, encoding='utf-8')
    print('生成:', out_path)

print('全部损失函数消融配置已生成。')
