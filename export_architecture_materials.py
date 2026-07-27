import os
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import rasterio

# =========================
# 默认路径
# =========================
IMG_DIR = './datasets/test/images'
LABEL_DIR = './datasets/test/labels'
PRED_INDEX_DIR = './datasets/pred_vis/dbknet/index_png'
OUT_DIR = './paper_materials/network_architecture'

# 显示用波段，6波段数据一般先用 3,2,1 或 2,1,0 试
RGB_BANDS = (2, 1, 0)

# 颜色：背景浅灰，不透水面黄，光伏紫
PALETTE = {
    0: (235, 235, 235),   # background
    1: (255, 204, 0),     # impervious surface
    2: (170, 40, 220),    # photovoltaic
}


def find_file(folder, stem):
    for ext in ['.tif', '.TIF', '.tiff', '.png', '.jpg']:
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def read_mask(path):
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr.astype(np.uint8)


def read_tif_rgb(path, bands=(2, 1, 0)):
    with rasterio.open(path) as src:
        band_ids = [b + 1 for b in bands]   # 这里把0-based转成rasterio的1-based
        band_ids = [min(max(1, b), src.count) for b in band_ids]
        arr = src.read(band_ids).astype(np.float32)

    arr = np.transpose(arr, (1, 2, 0))
    out = np.zeros_like(arr, dtype=np.uint8)

    for c in range(3):
        band = arr[:, :, c]
        valid = np.isfinite(band)
        p2, p98 = np.percentile(band[valid], (2, 98))
        if p98 <= p2:
            out[:, :, c] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            b = (band - p2) / (p98 - p2)
            b = np.clip(b, 0, 1)
            b = np.power(b, 0.9)
            out[:, :, c] = (b * 255).astype(np.uint8)

    return out


def mask_to_color(mask):
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in PALETTE.items():
        out[mask == cls] = color
    return out


def overlay(rgb, mask, alpha=0.65):
    color = mask_to_color(mask)
    out = rgb.copy().astype(np.float32)

    target = mask > 0
    out[target] = out[target] * (1 - alpha) + color[target].astype(np.float32) * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def center_crop_or_resize(img, size=512):
    h, w = img.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    crop = img[y0:y0+s, x0:x0+s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)


def choose_sample():
    """
    优先从标签中选同时含有不透水面和光伏的样本。
    如果标签没有，就从预测结果中选。
    """
    candidates = []

    if os.path.exists(LABEL_DIR):
        for f in sorted(os.listdir(LABEL_DIR)):
            if not f.lower().endswith(('.png', '.tif', '.tiff')):
                continue

            stem = os.path.splitext(f)[0]
            img_path = find_file(IMG_DIR, stem)
            if img_path is None:
                continue

            label_path = os.path.join(LABEL_DIR, f)
            mask = read_mask(label_path)

            imp_ratio = np.mean(mask == 1)
            pv_ratio = np.mean(mask == 2)
            score = min(imp_ratio, pv_ratio) * 10 + imp_ratio + pv_ratio

            if imp_ratio > 0.002 or pv_ratio > 0.002:
                candidates.append((score, stem))

    if len(candidates) == 0 and os.path.exists(PRED_INDEX_DIR):
        for f in sorted(os.listdir(PRED_INDEX_DIR)):
            if not f.lower().endswith('.png'):
                continue

            stem = os.path.splitext(f)[0]
            img_path = find_file(IMG_DIR, stem)
            if img_path is None:
                continue

            mask = read_mask(os.path.join(PRED_INDEX_DIR, f))
            imp_ratio = np.mean(mask == 1)
            pv_ratio = np.mean(mask == 2)
            score = min(imp_ratio, pv_ratio) * 10 + imp_ratio + pv_ratio

            if imp_ratio > 0.002 or pv_ratio > 0.002:
                candidates.append((score, stem))

    if len(candidates) == 0:
        raise RuntimeError('没有自动找到含目标的样本，请手动指定 --stem 文件名。')

    candidates = sorted(candidates, reverse=True)
    return candidates[0][1]


def make_6band_stack_icon(rgb, out_path, size=640):
    """
    制作类似论文网络图左侧的 6-band image 堆叠图标。
    用真实影像纹理作为最上层，其余层用不同颜色半透明块表示6波段。
    """
    canvas = Image.new('RGBA', (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(canvas)

    # 真实影像缩小作为最上层
    rgb_img = Image.fromarray(rgb).convert('RGBA')
    layer_w = int(size * 0.56)
    layer_h = int(size * 0.42)
    rgb_img = rgb_img.resize((layer_w, layer_h), Image.BILINEAR)

    start_x = int(size * 0.22)
    start_y = int(size * 0.18)
    dx, dy = -22, 18

    colors = [
        (80, 120, 255, 170),
        (0, 180, 180, 170),
        (60, 200, 80, 170),
        (250, 210, 50, 170),
        (240, 90, 70, 170),
        (150, 70, 220, 170),
    ]

    # 画下面5层
    for i in range(5, 0, -1):
        x = start_x + i * dx
        y = start_y + i * dy
        poly = [
            (x, y),
            (x + layer_w, y),
            (x + layer_w + 45, y + 35),
            (x + 45, y + 35)
        ]
        draw.polygon(poly, fill=colors[i], outline=(60, 60, 60, 180))

    # 最上层贴真实影像
    top_x = start_x
    top_y = start_y
    canvas.alpha_composite(rgb_img, (top_x, top_y))

    # 画立体边线
    draw.rectangle(
        [top_x, top_y, top_x + layer_w, top_y + layer_h],
        outline=(40, 40, 40, 255),
        width=3
    )

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 42)
    except:
        font = ImageFont.load_default()

    text = "Input\n6-band image"
    draw.multiline_text(
        (size * 0.27, size * 0.70),
        text,
        fill=(0, 0, 0, 255),
        font=font,
        spacing=8,
        align='center'
    )

    canvas.convert('RGBA').save(out_path)


def make_prediction_icon(pred_color, out_path, size=640):
    """
    制作网络右侧 Prediction 小图标。
    """
    canvas = Image.new('RGB', (size, size), 'white')
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 44)
    except:
        font = ImageFont.load_default()

    draw.text((size * 0.30, 25), "Prediction", fill=(0, 0, 0), font=font)

    img = Image.fromarray(pred_color).convert('RGB')
    img = img.resize((int(size * 0.72), int(size * 0.62)), Image.NEAREST)

    x = int(size * 0.14)
    y = int(size * 0.22)

    canvas.paste(img, (x, y))
    draw.rectangle(
        [x, y, x + img.size[0], y + img.size[1]],
        outline=(0, 0, 0),
        width=4
    )

    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stem', default=None, help='指定样本文件名，不带后缀，例如 00097')
    parser.add_argument('--rgb-bands', nargs=3, type=int, default=list(RGB_BANDS))
    parser.add_argument('--out-dir', default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.stem is None:
        stem = choose_sample()
        print('自动选择样本:', stem)
    else:
        stem = args.stem
        print('使用指定样本:', stem)

    img_path = find_file(IMG_DIR, stem)
    pred_path = os.path.join(PRED_INDEX_DIR, stem + '.png')

    if img_path is None:
        raise FileNotFoundError(f'找不到原图: {stem}')

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f'找不到DBKNet预测index图: {pred_path}')

    rgb = read_tif_rgb(img_path, tuple(args.rgb_bands))
    pred = read_mask(pred_path)

    rgb_crop = center_crop_or_resize(rgb, 512)
    pred_crop = center_crop_or_resize(pred, 512)

    pred_color = mask_to_color(pred_crop)
    pred_overlay = overlay(rgb_crop, pred_crop, alpha=0.65)

    # 输出素材
    Image.fromarray(rgb_crop).save(os.path.join(args.out_dir, '01_original_rgb.png'))
    Image.fromarray(pred_color).save(os.path.join(args.out_dir, '02_prediction_color.png'))
    Image.fromarray(pred_overlay).save(os.path.join(args.out_dir, '03_prediction_overlay.png'))

    make_6band_stack_icon(
        rgb_crop,
        os.path.join(args.out_dir, '04_input_6band_stack.png')
    )

    make_prediction_icon(
        pred_color,
        os.path.join(args.out_dir, '05_prediction_icon.png')
    )

    print('\n完成！素材输出目录：', args.out_dir)
    print('01_original_rgb.png：原始影像小图')
    print('02_prediction_color.png：预测分类图')
    print('03_prediction_overlay.png：原图叠加预测')
    print('04_input_6band_stack.png：左侧 Input 6-band image 图标')
    print('05_prediction_icon.png：右侧 Prediction 图标')


if __name__ == '__main__':
    main()
