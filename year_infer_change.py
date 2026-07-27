import os
import argparse
import tempfile
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import matplotlib.pyplot as plt

import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling

from mmseg.apis import init_segmentor, inference_segmentor


# 类别颜色：背景黑，不透水面黄，光伏紫
PALETTE = {
    0: (0, 0, 0),        # background
    1: (255, 255, 0),    # Impervious
    2: (160, 70, 255),   # Photovoltaic
}

CLASS_NAMES = {
    0: 'background',
    1: 'impervious',
    2: 'photovoltaic',
}


def find_year_image(image_dir, year):
    exact = os.path.join(image_dir, f'{year}.tif')
    if os.path.exists(exact):
        return exact

    exact2 = os.path.join(image_dir, f'{year}.TIF')
    if os.path.exists(exact2):
        return exact2

    for f in os.listdir(image_dir):
        if str(year) in f and f.lower().endswith(('.tif', '.tiff')):
            return os.path.join(image_dir, f)

    raise FileNotFoundError(f'在 {image_dir} 中找不到 {year} 年影像。请命名为 {year}.tif')


def mask_to_color(mask):
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in PALETTE.items():
        out[mask == cls] = color
    return out


def stretch_rgb(arr):
    """
    arr: H W 3
    """
    arr = arr.astype(np.float32)
    out = np.zeros_like(arr, dtype=np.uint8)

    for c in range(3):
        band = arr[:, :, c]
        valid = band[np.isfinite(band)]
        if valid.size == 0:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        if p98 <= p2:
            out[:, :, c] = 0
        else:
            b = (band - p2) / (p98 - p2)
            b = np.clip(b, 0, 1) * 255
            out[:, :, c] = b.astype(np.uint8)

    return out


def read_preview_rgb(img_path, rgb_bands=(2, 1, 0), max_size=2400):
    with rasterio.open(img_path) as src:
        h, w = src.height, src.width
        scale = max(h, w) / max_size if max(h, w) > max_size else 1
        out_h = int(h / scale)
        out_w = int(w / scale)

        bands = [b + 1 for b in rgb_bands]
        arr = src.read(
            bands,
            out_shape=(3, out_h, out_w),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    arr = np.transpose(arr, (1, 2, 0))
    return stretch_rgb(arr)


def read_preview_mask(mask_path, max_size=2400):
    with rasterio.open(mask_path) as src:
        h, w = src.height, src.width
        scale = max(h, w) / max_size if max(h, w) > max_size else 1
        out_h = int(h / scale)
        out_w = int(w / scale)
        mask = src.read(
            1,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest
        ).astype(np.uint8)
    return mask


def overlay_rgb_mask(rgb, mask, alpha=0.45):
    color = mask_to_color(mask)
    target = mask > 0
    out = rgb.copy().astype(np.float32)
    out[target] = out[target] * (1 - alpha) + color[target].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def save_preview_images(year, img_path, pred_tif, out_dir, rgb_bands=(2, 1, 0), max_size=2400, alpha=0.45):
    os.makedirs(out_dir, exist_ok=True)

    rgb = read_preview_rgb(img_path, rgb_bands=rgb_bands, max_size=max_size)
    mask = read_preview_mask(pred_tif, max_size=max_size)

    color = mask_to_color(mask)
    overlay = overlay_rgb_mask(rgb, mask, alpha=alpha)

    Image.fromarray(rgb).save(os.path.join(out_dir, f'{year}_original.png'))
    Image.fromarray(color).save(os.path.join(out_dir, f'{year}_prediction_color.png'))
    Image.fromarray(overlay).save(os.path.join(out_dir, f'{year}_prediction_overlay.png'))


def write_temp_tile(tile, tmp_path, src_profile):
    """
    tile: C H W
    """
    profile = src_profile.copy()
    profile.update(
        driver='GTiff',
        height=tile.shape[1],
        width=tile.shape[2],
        count=tile.shape[0],
        compress='lzw'
    )

    with rasterio.open(tmp_path, 'w', **profile) as dst:
        dst.write(tile)


def infer_one_year(model, img_path, out_tif, tile_size=256, device='cuda:0'):
    """
    分块推理大图，输出类别 GeoTIFF
    """
    with rasterio.open(img_path) as src:
        profile = src.profile.copy()
        h, w = src.height, src.width
        count = src.count

        if count < 6:
            raise ValueError(f'{img_path} 波段数为 {count}，模型需要 6 波段输入。')

        out_profile = profile.copy()
        out_profile.update(
            driver='GTiff',
            count=1,
            dtype=rasterio.uint8,
            compress='lzw',
            nodata=255
        )

        os.makedirs(os.path.dirname(out_tif), exist_ok=True)

        with rasterio.open(out_tif, 'w', **out_profile) as dst:
            rows = list(range(0, h, tile_size))
            cols = list(range(0, w, tile_size))
            total = len(rows) * len(cols)

            src_tile_profile = profile.copy()

            with tempfile.TemporaryDirectory() as tmpdir:
                pbar = tqdm(total=total, desc=os.path.basename(img_path))

                for row in rows:
                    for col in cols:
                        win_h = min(tile_size, h - row)
                        win_w = min(tile_size, w - col)
                        window = Window(col, row, win_w, win_h)

                        tile = src.read(window=window)

                        # 只取前6波段，保证和训练输入一致
                        tile = tile[:6, :, :]

                        # 边缘不足256时补齐
                        if win_h != tile_size or win_w != tile_size:
                            pad_tile = np.zeros((tile.shape[0], tile_size, tile_size), dtype=tile.dtype)
                            pad_tile[:, :win_h, :win_w] = tile
                            tile_for_infer = pad_tile
                        else:
                            tile_for_infer = tile

                        tmp_tile = os.path.join(tmpdir, 'tile.tif')
                        write_temp_tile(tile_for_infer, tmp_tile, src_tile_profile)

                        result = inference_segmentor(model, tmp_tile)
                        pred = result[0] if isinstance(result, (list, tuple)) else result
                        pred = pred.astype(np.uint8)

                        pred_crop = pred[:win_h, :win_w]
                        dst.write(pred_crop, 1, window=window)

                        pbar.update(1)

                pbar.close()

    return out_tif


def compute_area(pred_tif, pixel_size=30.0):
    with rasterio.open(pred_tif) as src:
        pred = src.read(1)

    pixel_area_km2 = (pixel_size * pixel_size) / 1e6

    stats = {}
    for cls in [0, 1, 2]:
        count = int(np.sum(pred == cls))
        area = count * pixel_area_km2
        stats[cls] = {
            'pixels': count,
            'area_km2': area
        }

    return stats


def plot_area_trend(area_csv, out_png):
    years = []
    impervious = []
    pv = []

    with open(area_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            years.append(int(row['year']))
            impervious.append(float(row['impervious_area_km2']))
            pv.append(float(row['photovoltaic_area_km2']))

    plt.figure(figsize=(6.2, 4.0), dpi=300)
    plt.plot(years, impervious, marker='o', linewidth=2, label='Impervious')
    plt.plot(years, pv, marker='s', linewidth=2, label='Photovoltaic')
    plt.xlabel('Year')
    plt.ylabel('Area (km²)')
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches='tight')
    plt.close()


def make_year_panel(years, preview_dir, out_png):
    """
    生成跨年份对比图：Year / Original / Overlay / Color mask
    """
    tile_w, tile_h = 320, 320
    header_h = 45
    label_w = 90

    cols = ['Original', 'Overlay', 'Prediction']
    nrows = len(years)
    ncols = len(cols)

    canvas_w = label_w + ncols * tile_w
    canvas_h = header_h + nrows * tile_h

    canvas = Image.new('RGB', (canvas_w, canvas_h), 'white')
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("DejaVuSans.ttf", 22)
        font_year = ImageFont.truetype("DejaVuSans.ttf", 22)
    except:
        font_title = ImageFont.load_default()
        font_year = ImageFont.load_default()

    for j, name in enumerate(cols):
        x = label_w + j * tile_w + 70
        draw.text((x, 12), name, fill='black', font=font_title)

    for i, year in enumerate(years):
        y = header_h + i * tile_h
        draw.text((15, y + tile_h // 2 - 12), str(year), fill='black', font=font_year)

        paths = [
            os.path.join(preview_dir, f'{year}_original.png'),
            os.path.join(preview_dir, f'{year}_prediction_overlay.png'),
            os.path.join(preview_dir, f'{year}_prediction_color.png'),
        ]

        for j, p in enumerate(paths):
            if os.path.exists(p):
                img = Image.open(p).convert('RGB').resize((tile_w, tile_h), Image.BILINEAR)
            else:
                img = Image.new('RGB', (tile_w, tile_h), (240, 240, 240))
            canvas.paste(img, (label_w + j * tile_w, y))

    canvas.save(out_png)


def evaluate_if_labels_exist(years, label_dir, pred_dir, out_csv):
    """
    如果 label_dir 下有 2015.png / 2015.tif 等标签，则自动计算精度。
    没有标签就跳过。
    """
    if label_dir is None or not os.path.exists(label_dir):
        return

    rows = []

    for year in years:
        pred_path = os.path.join(pred_dir, f'{year}_pred.tif')
        label_path = None
        for ext in ['.png', '.tif', '.tiff']:
            p = os.path.join(label_dir, f'{year}{ext}')
            if os.path.exists(p):
                label_path = p
                break

        if label_path is None:
            continue

        with rasterio.open(pred_path) as src:
            pred = src.read(1)

        if label_path.lower().endswith(('.tif', '.tiff')):
            with rasterio.open(label_path) as src:
                gt = src.read(1)
        else:
            gt = np.array(Image.open(label_path))
            if gt.ndim == 3:
                gt = gt[:, :, 0]

        if pred.shape != gt.shape:
            print(f'{year} 标签尺寸与预测尺寸不一致，跳过评价。')
            continue

        valid = gt != 255
        pred_v = pred[valid]
        gt_v = gt[valid]

        class_ious = []
        class_dices = []

        for cls in [0, 1, 2]:
            tp = np.sum((pred_v == cls) & (gt_v == cls))
            fp = np.sum((pred_v == cls) & (gt_v != cls))
            fn = np.sum((pred_v != cls) & (gt_v == cls))

            iou = tp / (tp + fp + fn + 1e-6)
            dice = 2 * tp / (2 * tp + fp + fn + 1e-6)

            class_ious.append(iou)
            class_dices.append(dice)

        aacc = np.mean(pred_v == gt_v)

        rows.append({
            'year': year,
            'aAcc': aacc * 100,
            'mIoU': np.mean(class_ious) * 100,
            'mDice': np.mean(class_dices) * 100,
            'IS_IoU': class_ious[1] * 100,
            'PV_IoU': class_ious[2] * 100,
        })

    if not rows:
        return

    with open(out_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['year', 'aAcc', 'mIoU', 'mDice', 'IS_IoU', 'PV_IoU'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'跨年份有标签评价结果已保存: {out_csv}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image-dir', default='./datasets/year_images')
    parser.add_argument('--years', nargs='+', type=int, default=[2015, 2018, 2021, 2025])
    parser.add_argument('--config', default='./my_config/base_all.py')
    parser.add_argument('--checkpoint', default='./work_dirs/jiaxin_rerun_20260501/base_all/iter_10000.pth')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out-dir', default='./outputs/year_generalization')
    parser.add_argument('--tile-size', type=int, default=256)
    parser.add_argument('--pixel-size', type=float, default=30.0)
    parser.add_argument('--rgb-bands', nargs=3, type=int, default=[2, 1, 0])
    parser.add_argument('--preview-max-size', type=int, default=2400)
    parser.add_argument('--alpha', type=float, default=0.45)
    parser.add_argument('--skip-infer', action='store_true')
    parser.add_argument('--label-dir', default=None, help='可选：若有跨年份标签，放在此目录，命名为 2015.png/2015.tif')
    args = parser.parse_args()

    years = args.years
    out_dir = args.out_dir
    pred_dir = os.path.join(out_dir, 'pred_tif')
    preview_dir = os.path.join(out_dir, 'preview_png')
    plot_dir = os.path.join(out_dir, 'plots')

    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    if not args.skip_infer:
        print('加载模型...')
        model = init_segmentor(args.config, args.checkpoint, device=args.device)
    else:
        model = None

    area_rows = []

    for year in years:
        print(f'\n========== 处理 {year} ==========')
        img_path = find_year_image(args.image_dir, year)
        pred_tif = os.path.join(pred_dir, f'{year}_pred.tif')

        if not args.skip_infer:
            infer_one_year(
                model=model,
                img_path=img_path,
                out_tif=pred_tif,
                tile_size=args.tile_size,
                device=args.device
            )
        else:
            if not os.path.exists(pred_tif):
                raise FileNotFoundError(f'--skip-infer 已启用，但找不到 {pred_tif}')

        save_preview_images(
            year=year,
            img_path=img_path,
            pred_tif=pred_tif,
            out_dir=preview_dir,
            rgb_bands=tuple(args.rgb_bands),
            max_size=args.preview_max_size,
            alpha=args.alpha
        )

        stats = compute_area(pred_tif, pixel_size=args.pixel_size)

        area_rows.append({
            'year': year,
            'background_pixels': stats[0]['pixels'],
            'impervious_pixels': stats[1]['pixels'],
            'photovoltaic_pixels': stats[2]['pixels'],
            'background_area_km2': stats[0]['area_km2'],
            'impervious_area_km2': stats[1]['area_km2'],
            'photovoltaic_area_km2': stats[2]['area_km2'],
            'target_area_km2': stats[1]['area_km2'] + stats[2]['area_km2'],
        })

    area_csv = os.path.join(out_dir, 'area_statistics.csv')
    with open(area_csv, 'w', newline='', encoding='utf-8-sig') as f:
        fieldnames = [
            'year',
            'background_pixels',
            'impervious_pixels',
            'photovoltaic_pixels',
            'background_area_km2',
            'impervious_area_km2',
            'photovoltaic_area_km2',
            'target_area_km2'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(area_rows)

    print(f'\n面积统计表已保存: {area_csv}')

    trend_png = os.path.join(plot_dir, 'area_trend.png')
    plot_area_trend(area_csv, trend_png)
    print(f'面积变化折线图已保存: {trend_png}')

    panel_png = os.path.join(plot_dir, 'cross_year_panel.png')
    make_year_panel(years, preview_dir, panel_png)
    print(f'跨年份可视化图已保存: {panel_png}')

    eval_csv = os.path.join(out_dir, 'cross_year_metrics.csv')
    evaluate_if_labels_exist(years, args.label_dir, pred_dir, eval_csv)

    print('\n全部完成！')
    print(f'预测 GeoTIFF: {pred_dir}')
    print(f'年度预览 PNG: {preview_dir}')
    print(f'统计与图表: {out_dir}')


if __name__ == '__main__':
    main()
