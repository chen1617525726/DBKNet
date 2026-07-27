"""
生成 Datasat8：空间独立 train / test 数据集

特点：
1. 先按空间块划分 train / test；
2. 再在各自空间区域内裁剪 256×256 patch；
3. train 和 test 空间位置不重叠；
4. 使用鄂尔多斯行政边界过滤研究区外 patch；
5. 过滤 ignore 比例过高的 patch；
6. 保留正样本和一定数量纯背景负样本；
7. 强正样本只在 train 中重复增强，避免泄漏到 test。
"""

import os
import random
import shutil
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from tqdm import tqdm
import geopandas as gpd

# ===================== 路径配置 =====================
IMAGE_PATH = '/media/lpx/2TB/chenjiaxin/CJ2025.TIF'
LABEL_PATH = '/media/lpx/2TB/chenjiaxin/biaoqian4.tif'
BOUNDARY_SHP = '/media/lpx/2TB/chenjiaxin/行政区划/eeds.shp'

OUTPUT_ROOT = '/media/lpx/2TB/chenjiaxin/2026-04-24-01/Datasat8'

# ===================== 切片参数 =====================
PATCH_SIZE = 256
STRIDE = 128

# 空间块大小，必须明显大于 PATCH_SIZE
BLOCK_SIZE = 2048

# ===================== 样本筛选参数 =====================
MIN_TARGET_RATIO = 0.02        # 正样本：IS + PV >= 2%
STRONG_TARGET_RATIO = 0.10     # 强正样本：IS + PV >= 10%
MAX_IGNORE_RATIO = 0.50        # ignore > 50% 丢弃
MIN_BOUNDARY_RATIO = 0.50      # 行政区内像素比例低于 50% 丢弃

# 纯背景负样本数量
NEG_COUNT = {
    'train': 2000,
    'test': 500,
}

# 空间块 train / test 比例
SPLIT_RATIO = (0.8, 0.2)

RANDOM_SEED = 42
# ====================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def make_dirs():
    if os.path.exists(OUTPUT_ROOT):
        print(f"删除旧目录: {OUTPUT_ROOT}")
        shutil.rmtree(OUTPUT_ROOT)

    for split in ['train', 'test']:
        os.makedirs(os.path.join(OUTPUT_ROOT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_ROOT, split, 'masks'), exist_ok=True)


def split_blocks(H, W):
    n_by = int(np.ceil(H / BLOCK_SIZE))
    n_bx = int(np.ceil(W / BLOCK_SIZE))

    blocks = []

    for by in range(n_by):
        for bx in range(n_bx):
            y0 = by * BLOCK_SIZE
            x0 = bx * BLOCK_SIZE
            y1 = min((by + 1) * BLOCK_SIZE, H)
            x1 = min((bx + 1) * BLOCK_SIZE, W)

            if (y1 - y0) < PATCH_SIZE or (x1 - x0) < PATCH_SIZE:
                continue

            blocks.append((by, bx))

    random.shuffle(blocks)

    n_total = len(blocks)
    n_train = int(n_total * SPLIT_RATIO[0])

    train_blocks = set(blocks[:n_train])
    test_blocks = set(blocks[n_train:])

    block_to_split = {}

    for b in train_blocks:
        block_to_split[b] = 'train'
    for b in test_blocks:
        block_to_split[b] = 'test'

    print("\n空间块划分结果:")
    print(f"  total blocks: {n_total}")
    print(f"  train blocks: {len(train_blocks)}")
    print(f"  test blocks:  {len(test_blocks)}")

    return block_to_split


def get_patch_split(y, x, block_to_split):
    by0 = y // BLOCK_SIZE
    bx0 = x // BLOCK_SIZE
    by1 = (y + PATCH_SIZE - 1) // BLOCK_SIZE
    bx1 = (x + PATCH_SIZE - 1) // BLOCK_SIZE

    # patch 跨越空间块边界时丢弃，避免 train/test 交界处重叠
    if by0 != by1 or bx0 != bx1:
        return None

    return block_to_split.get((by0, bx0), None)


def save_patch(img_src, lbl_src, split_name, idx, y, x):
    win = Window(x, y, PATCH_SIZE, PATCH_SIZE)

    img = img_src.read(window=win).astype(np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    img = np.clip(img, 0, 1)

    mask = lbl_src.read(1, window=win).astype(np.uint8)

    img_profile = img_src.profile.copy()
    img_profile.update({
        'driver': 'GTiff',
        'height': PATCH_SIZE,
        'width': PATCH_SIZE,
        'count': img_src.count,
        'dtype': 'float32',
        'compress': 'lzw',
        'transform': rasterio.windows.transform(win, img_src.transform)
    })

    mask_profile = lbl_src.profile.copy()
    mask_profile.update({
        'driver': 'GTiff',
        'height': PATCH_SIZE,
        'width': PATCH_SIZE,
        'count': 1,
        'dtype': 'uint8',
        'compress': 'lzw',
        'nodata': 255,
        'transform': rasterio.windows.transform(win, lbl_src.transform)
    })

    fname = f"{split_name}_{idx:05d}_{y}_{x}.tif"

    img_out = os.path.join(OUTPUT_ROOT, split_name, 'images', fname)
    mask_out = os.path.join(OUTPUT_ROOT, split_name, 'masks', fname)

    with rasterio.open(img_out, 'w', **img_profile) as dst:
        dst.write(img)

    with rasterio.open(mask_out, 'w', **mask_profile) as dst:
        dst.write(mask, 1)


def main():
    make_dirs()

    print("打开影像和标签...")
    img_src = rasterio.open(IMAGE_PATH)
    lbl_src = rasterio.open(LABEL_PATH)

    assert img_src.width == lbl_src.width, "影像和标签宽度不一致"
    assert img_src.height == lbl_src.height, "影像和标签高度不一致"

    H, W = img_src.height, img_src.width

    print(f"影像尺寸: {W} x {H}")
    print(f"影像波段数: {img_src.count}")

    print("\n读取并栅格化行政边界...")
    gdf = gpd.read_file(BOUNDARY_SHP)

    if gdf.crs != img_src.crs:
        print(f"边界重投影: {gdf.crs} → {img_src.crs}")
        gdf = gdf.to_crs(img_src.crs)

    shapes = [(geom, 1) for geom in gdf.geometry]

    boundary_mask = rasterize(
        shapes,
        out_shape=(H, W),
        transform=img_src.transform,
        fill=0,
        dtype=np.uint8
    )

    print(f"边界内像素占比: {boundary_mask.sum() / boundary_mask.size * 100:.2f}%")

    block_to_split = split_blocks(H, W)

    thresh_min = int(PATCH_SIZE * PATCH_SIZE * MIN_TARGET_RATIO)
    thresh_strong = int(PATCH_SIZE * PATCH_SIZE * STRONG_TARGET_RATIO)
    thresh_ignore = int(PATCH_SIZE * PATCH_SIZE * MAX_IGNORE_RATIO)
    thresh_boundary = int(PATCH_SIZE * PATCH_SIZE * MIN_BOUNDARY_RATIO)

    ys = list(range(0, H - PATCH_SIZE + 1, STRIDE))
    xs = list(range(0, W - PATCH_SIZE + 1, STRIDE))

    if ys[-1] != H - PATCH_SIZE:
        ys.append(H - PATCH_SIZE)
    if xs[-1] != W - PATCH_SIZE:
        xs.append(W - PATCH_SIZE)

    samples = {
        'train': {'pos': [], 'strong': [], 'neg': []},
        'test': {'pos': [], 'strong': [], 'neg': []},
    }

    print("\n扫描 patch...")
    for y in tqdm(ys):
        for x in xs:
            split_name = get_patch_split(y, x, block_to_split)

            if split_name is None:
                continue

            bd_patch = boundary_mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            if int(bd_patch.sum()) < thresh_boundary:
                continue

            win = Window(x, y, PATCH_SIZE, PATCH_SIZE)
            mask = lbl_src.read(1, window=win)

            n_ignore = int((mask == 255).sum())

            if n_ignore > thresh_ignore:
                continue

            n_is = int((mask == 1).sum())
            n_pv = int((mask == 2).sum())
            n_target = n_is + n_pv

            item = (y, x, n_is, n_pv, n_ignore)

            if n_target >= thresh_strong:
                samples[split_name]['pos'].append(item)
                samples[split_name]['strong'].append(item)
            elif n_target >= thresh_min:
                samples[split_name]['pos'].append(item)
            elif n_target == 0:
                samples[split_name]['neg'].append(item)

    final_samples = {}

    print("\n采样统计:")
    for split_name in ['train', 'test']:
        pos = samples[split_name]['pos']
        strong = samples[split_name]['strong']
        neg = samples[split_name]['neg']

        n_neg = min(NEG_COUNT[split_name], len(neg))
        neg_sampled = random.sample(neg, n_neg) if n_neg > 0 else []

        # 强正样本只在 train 中重复一次
        if split_name == 'train':
            merged = pos + neg_sampled + strong
        else:
            merged = pos + neg_sampled

        random.shuffle(merged)
        final_samples[split_name] = merged

        print(f"  {split_name}:")
        print(f"    pos: {len(pos)}")
        print(f"    strong: {len(strong)}")
        print(f"    neg candidates: {len(neg)}")
        print(f"    neg sampled: {n_neg}")
        print(f"    final patches: {len(merged)}")

    print("\n写入文件...")
    for split_name in ['train', 'test']:
        class_counts = {0: 0, 1: 0, 2: 0, 255: 0}
        split_samples = final_samples[split_name]

        for idx, (y, x, n_is, n_pv, n_ignore) in enumerate(tqdm(split_samples, desc=split_name)):
            win = Window(x, y, PATCH_SIZE, PATCH_SIZE)
            mask = lbl_src.read(1, window=win)

            for v in [0, 1, 2, 255]:
                class_counts[v] += int((mask == v).sum())

            save_patch(img_src, lbl_src, split_name, idx, y, x)

        total_px = sum(class_counts.values())

        print(f"\n{split_name} 类别占比:")
        for v in [0, 1, 2, 255]:
            name = {0: '背景', 1: 'IS', 2: '光伏', 255: 'ignore'}[v]
            ratio = class_counts[v] / max(1, total_px) * 100
            print(f"  {v} ({name}): {ratio:.4f}%")

    img_src.close()
    lbl_src.close()

    print(f"\n✓ Datasat8 空间独立 train/test 数据集生成完成: {OUTPUT_ROOT}")


if __name__ == '__main__':
    main()
