import os
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import rasterio
except ImportError:
    rasterio = None


TEST_IMG_DIR = './datasets/test/images'
TEST_LABEL_DIR = './datasets/test/labels'
PRED_ROOT = './datasets/pred_vis'
SAVE_ROOT = './datasets/pred_vis/ppt_tiles_fixed'
os.makedirs(SAVE_ROOT, exist_ok=True)

RGB_BANDS = (2, 1, 0)
ALPHA = 0.45
OUT_SIZE = 512

PALETTE = {
    0: (0, 0, 0),
    1: (255, 255, 0),      # Impervious 黄色
    2: (160, 70, 255),     # Photovoltaic 紫色
}

MODELS = [
    ('FCN-R18', 'fcn_resnet18'),
    ('U-Net', 'unet'),
    ('PSPNet', 'pspnet'),
    ('DeepLabV3plus', 'deeplabv3plus'),
    ('SegFormer', 'segformer'),
    ('PIDNet', 'pidnet'),
    ('DBKNet', 'dbknet'),
]


def safe_name(s):
    return s.replace(' ', '_').replace('/', '_').replace('\\', '_').replace('+', 'plus')


def find_file(folder, stem):
    for ext in ['.tif', '.tiff', '.png', '.jpg', '.jpeg']:
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def read_mask(path):
    mask = np.array(Image.open(path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def read_raw_bands(img_path, bands=(2, 1, 0)):
    if rasterio is not None:
        with rasterio.open(img_path) as src:
            arr = src.read([b + 1 for b in bands]).astype(np.float32)
        arr = np.transpose(arr, (1, 2, 0))
    else:
        import tifffile as tiff
        arr0 = tiff.imread(img_path)
        if arr0.ndim == 3 and arr0.shape[0] <= 10:
            arr0 = np.transpose(arr0, (1, 2, 0))
        arr = arr0[:, :, list(bands)].astype(np.float32)
    return arr


def stretch_rgb(raw):
    out = np.zeros_like(raw, dtype=np.uint8)
    for c in range(3):
        band = raw[:, :, c]
        p2, p98 = np.percentile(band[np.isfinite(band)], (2, 98))
        if p98 <= p2:
            out[:, :, c] = 0
        else:
            b = (band - p2) / (p98 - p2)
            b = np.clip(b, 0, 1) * 255
            out[:, :, c] = b.astype(np.uint8)
    return out


def image_quality_ok(raw):
    rgb = stretch_rgb(raw)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    black_ratio = (gray < 10).mean()
    white_ratio = (gray > 245).mean()
    std_val = gray.std()
    mean_val = gray.mean()

    # 更严格过滤黑白边缘图、纯灰图、无效图
    if black_ratio > 0.18:
        return False
    if white_ratio > 0.18:
        return False
    if std_val < 18:
        return False
    if mean_val < 35 or mean_val > 220:
        return False

    return True


def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in PALETTE.items():
        color[mask == cls_id] = rgb
    return color


def overlay_mask_on_rgb(rgb, mask, alpha=0.45):
    color = mask_to_color(mask)
    target = mask > 0
    out = rgb.copy().astype(np.float32)
    out[target] = out[target] * (1 - alpha) + color[target].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_img(img, size=512):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def add_title(img, title, title_h=58):
    pil = Image.fromarray(img)
    w, h = pil.size
    canvas = Image.new('RGB', (w, h + title_h), 'white')
    canvas.paste(pil, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 30)
    except:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), title, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((w - tw) // 2, 12), title, fill='black', font=font)
    return np.array(canvas)


def calc_score(mask):
    imp = mask == 1
    pv = mask == 2
    imp_ratio = imp.mean()
    pv_ratio = pv.mean()
    mixed_score = min(imp_ratio, pv_ratio)

    return imp_ratio, pv_ratio, mixed_score


# 读取原来选好的样本
old_txt = './datasets/pred_vis/auto_good_overlay/selected_cases.txt'
if not os.path.exists(old_txt):
    old_txt = './datasets/pred_vis/auto_cases_overlay/selected_cases.txt'

selected = []
if os.path.exists(old_txt):
    with open(old_txt, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                case_name = ' '.join(parts[:-1])
                stem = parts[-1]
                selected.append({'case_name': case_name, 'stem': stem})

if len(selected) == 0:
    raise RuntimeError('没有找到已有 selected_cases.txt，请先运行之前的自动选图脚本。')

# 原第5个样本视为坏样本
bad_stems = set()
for item in selected:
    if 'PV-IS' in item['case_name'] or 'mixed' in item['case_name'].lower():
        bad_stems.add(item['stem'])

# 避免和其他行重复
used_other = set([x['stem'] for x in selected if x['stem'] not in bad_stems])

# 重新找一个更好的混合样本
candidates = []
for fname in sorted(os.listdir(TEST_LABEL_DIR)):
    if not fname.lower().endswith('.png'):
        continue

    stem = os.path.splitext(fname)[0]
    if stem in bad_stems or stem in used_other:
        continue

    img_path = find_file(TEST_IMG_DIR, stem)
    label_path = os.path.join(TEST_LABEL_DIR, fname)

    if img_path is None:
        continue

    try:
        raw = read_raw_bands(img_path, RGB_BANDS)
    except Exception:
        continue

    if not image_quality_ok(raw):
        continue

    mask = read_mask(label_path)
    imp_ratio, pv_ratio, mixed_score = calc_score(mask)

    # 光伏+不透水面都要有，且不能太少
    if imp_ratio > 0.006 and pv_ratio > 0.006:
        candidates.append({
            'stem': stem,
            'img_path': img_path,
            'label_path': label_path,
            'imp_ratio': imp_ratio,
            'pv_ratio': pv_ratio,
            'mixed_score': mixed_score,
        })

if len(candidates) == 0:
    raise RuntimeError('没有找到合格的 PV-IS mixed 样本，可以适当降低 imp_ratio 和 pv_ratio 阈值。')

candidates = sorted(candidates, key=lambda x: x['mixed_score'], reverse=True)
new_mixed = candidates[0]

print('重新筛选到的 PV-IS mixed 样本：')
print(new_mixed['stem'], 'IS=', round(new_mixed['imp_ratio'], 4), 'PV=', round(new_mixed['pv_ratio'], 4))

# 替换 selected 里的混合样本
new_selected = []
replaced = False
for item in selected:
    if ('PV-IS' in item['case_name']) or ('mixed' in item['case_name'].lower()):
        new_selected.append({'case_name': 'PV-IS mixed', 'stem': new_mixed['stem']})
        replaced = True
    else:
        new_selected.append(item)

if not replaced:
    new_selected.insert(4, {'case_name': 'PV-IS mixed', 'stem': new_mixed['stem']})

# 导出 PPT 单图
index_csv = os.path.join(SAVE_ROOT, 'ppt_tile_index.csv')

with open(index_csv, 'w', newline='', encoding='utf-8-sig') as fcsv:
    writer = csv.writer(fcsv)
    writer.writerow(['case_no', 'case_name', 'stem', 'tile_name', 'tile_path'])

    for idx, item in enumerate(new_selected, start=1):
        case_name = safe_name(item['case_name'])
        stem = item['stem']

        img_path = find_file(TEST_IMG_DIR, stem)
        label_path = find_file(TEST_LABEL_DIR, stem)

        if img_path is None or label_path is None:
            print('跳过，找不到原图或标签:', stem)
            continue

        raw = read_raw_bands(img_path, RGB_BANDS)
        rgb = stretch_rgb(raw)
        gt = read_mask(label_path)

        case_dir = os.path.join(SAVE_ROOT, f'{idx:02d}_{case_name}_{stem}')
        no_title_dir = os.path.join(case_dir, 'no_title')
        with_title_dir = os.path.join(case_dir, 'with_title')
        os.makedirs(no_title_dir, exist_ok=True)
        os.makedirs(with_title_dir, exist_ok=True)

        tiles = []

        original = resize_img(rgb, OUT_SIZE)
        tiles.append(('00_Original', 'Original', original))

        gt_overlay = overlay_mask_on_rgb(rgb, gt, ALPHA)
        gt_overlay = resize_img(gt_overlay, OUT_SIZE)
        tiles.append(('01_Ground_truth', 'Ground truth', gt_overlay))

        for m_i, (show_name, folder_name) in enumerate(MODELS, start=2):
            pred_path = os.path.join(PRED_ROOT, folder_name, 'index_png', stem + '.png')

            if os.path.exists(pred_path):
                pred = read_mask(pred_path)
                pred_overlay = overlay_mask_on_rgb(rgb, pred, ALPHA)
                pred_overlay = resize_img(pred_overlay, OUT_SIZE)
            else:
                pred_overlay = np.ones((OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8) * 240
                cv2.putText(pred_overlay, 'Missing', (80, OUT_SIZE // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            tiles.append((f'{m_i:02d}_{safe_name(show_name)}', show_name, pred_overlay))

        for file_prefix, title, arr in tiles:
            save_no_title = os.path.join(no_title_dir, file_prefix + '.png')
            Image.fromarray(arr).save(save_no_title)
            writer.writerow([idx, item['case_name'], stem, title, save_no_title])

            titled = add_title(arr, title)
            save_with_title = os.path.join(with_title_dir, file_prefix + '.png')
            Image.fromarray(titled).save(save_with_title)

        print(f'完成 Case {idx}: {item["case_name"]} -> {case_dir}')

# 保存新的 selected_cases
new_txt = os.path.join(SAVE_ROOT, 'selected_cases_fixed.txt')
with open(new_txt, 'w', encoding='utf-8') as f:
    for item in new_selected:
        f.write(f"{item['case_name']}\t{item['stem']}\n")

print('\n全部完成！')
print('新的 PPT 单图目录:', SAVE_ROOT)
print('新的样本列表:', new_txt)
print('索引表:', index_csv)
